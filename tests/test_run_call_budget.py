"""The per-run provider-call ceiling, after it stopped refusing planned work.

**The failure this is written from.** A transcript reconstruction on
2026-10-26 (run `a6c04ba8-c459-420a-a4dc-c790b786a3e7`) chunked its source into
fifteen units, made fifteen extraction calls and fifteen second looks, and had
every one of the thirty succeed. The thirty-first call - synthesis, the stage
that turns the findings into a flow - was refused by
`RunBudget.reserve` with "the run reached its provider-call budget", against a
configured ceiling of exactly thirty. Nothing had looped, nothing had failed,
and the entire thirty calls had been paid for.

The ceiling was conflating two counts that are not the same thing:

* **planned units** - chunks, batches, screens, stages - a finite list derived
  from the source before any call is made. Fifteen chunks is how a
  fifteen-chunk transcript is processed.
* **retries of one failed request** - which genuinely need bounding, and are
  bounded where they are issued: `range(MAX_REPAIR_ATTEMPTS + 1)` in test
  generation, `flow_repair_attempts` per flow stage,
  `testgen_max_gap_fill_passes` for a coverage pass. None of those loops can
  be re-entered and none of them consults this ceiling.

So a run now declares its plan (`RunBudget.admit_plan`) before its first call
and the ceiling widens by exactly that, while the configured setting goes on
bounding whatever a run did *not* plan - and, like every other ceiling in the
system, it refuses only where `llm_budget_enforced` says ceilings may refuse.

These tests pin both halves: the planned work that must proceed, and the
bounds that must still hold. Every provider here is a `FakeProvider`; nothing
in this file reaches a network, and no credential is read.
"""

import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, LLMError
from app.flow.budget import RunBudget
from app.flow.service import (
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
)
from app.llm.base import REPAIRABLE_OUTPUT
from app.models import ProcessingRun
from app.models.artifact import FlowVersion
from app.testgen.service import (
    MAX_REPAIR_ATTEMPTS,
    PURPOSE,
    REPAIR_PURPOSE,
    TestGenerationService,
)
from tests.fakes import FakeProvider
from tests.test_flow_transcript import (
    calls_of,
    chunk_segments,
    english_segments,
    seed_transcript,
    transcript_service,
)
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    qa_cases_for_screen,
    seed_approved,
    valid_suite_payload,
)
from tests.transcript_flow_fixtures import (
    ENGLISH_FINDINGS,
    batch_for,
    merged_evidence,
    synthesis_script,
)

#: Low enough that the old ceiling would have refused this fixture's second
#: call, and deliberately kept low in every test below: the point is that the
#: number no longer decides whether planned work may run, not that a bigger
#: number was chosen.
TINY_CEILING = 2


def planned_transcript(db_session: Session, project_id: uuid.UUID) -> tuple[Any, Any]:
    """A seeded multi-chunk transcript and the responses a whole run needs."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    assert len(chunks) > TINY_CEILING, "the fixture must outgrow the ceiling"
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    return chunks, [*batches, *synthesis_script(merged_evidence(batches))]


# --- 1. planned work proceeds ----------------------------------------------------


def test_a_planned_transcript_run_is_not_refused(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Property 1: the run the ceiling used to stop now finishes.

    With enforcement *on*, which is the stronger statement: this is not the
    spending switch letting it through, it is the plan.
    """
    chunks, responses = planned_transcript(db_session, project_id)
    service = transcript_service(
        *responses,
        attempts=0,
        flow_max_provider_calls_per_run=TINY_CEILING,
        llm_budget_enforced=True,
    )

    result = service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes.count(TRANSCRIPT_EXTRACT_PURPOSE) == len(chunks)
    assert TRANSCRIPT_FLOW_PURPOSE in purposes, "the stage that used to be refused"
    assert db_session.get(FlowVersion, result.flow_version.id) is not None


def test_every_planned_chunk_is_asked_about_exactly_once(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Property 2: more batches, and no batch asked twice.

    A wider ceiling must not turn into a run that re-does work. Each
    extraction call carries its own chunk, so the prompts are all distinct
    and there are exactly as many as the plan said.
    """
    chunks, responses = planned_transcript(db_session, project_id)
    service = transcript_service(
        *responses,
        attempts=0,
        flow_max_provider_calls_per_run=TINY_CEILING,
        llm_budget_enforced=True,
    )

    service.reconstruct(db_session, project_id=project_id)

    extractions = [call for call in calls_of(service) if call.purpose == TRANSCRIPT_EXTRACT_PURPOSE]
    assert len(extractions) == len(chunks)
    assert len({call.prompt for call in extractions}) == len(chunks), (
        "no chunk was asked about twice"
    )


def test_the_run_reports_the_plan_it_was_given_room_for(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Property 1, on the telemetry: the count is still taken and still read back."""
    _, responses = planned_transcript(db_session, project_id)
    service = transcript_service(
        *responses,
        attempts=0,
        flow_max_provider_calls_per_run=TINY_CEILING,
        llm_budget_enforced=True,
    )

    result = service.reconstruct(db_session, project_id=project_id)

    run = db_session.get(ProcessingRun, result.processing_run_id)
    reported = run.input_summary["run_budget"]
    assert reported["calls_made"] == len(calls_of(service))
    assert reported["calls_configured"] == TINY_CEILING
    assert reported["calls_planned"] > TINY_CEILING
    assert reported["calls_allowed"] == TINY_CEILING + reported["calls_planned"]
    assert reported["estimated_cost"] is not None, "spend is still priced"


# --- 2. the bounds that must still hold ------------------------------------------


def test_the_ceiling_still_refuses_what_a_run_did_not_plan() -> None:
    """Property 4: the allowance on top of the plan is unchanged.

    Without this the change would be "remove the ceiling", which is not what
    it is: three declared units buy three calls, and the configured two are
    still all that anything unplanned gets.
    """
    limit = RunBudget(max_calls=2, max_output_tokens=1_000_000)
    limit.admit_plan(3, stage="extract")

    for index in range(5):
        limit.reserve(purpose=f"planned-{index}", max_output_tokens=10)
    with pytest.raises(AppError) as exc:
        limit.reserve(purpose="unplanned", max_output_tokens=10)

    assert exc.value.details["limit"] == "calls"
    assert exc.value.details["limit_allowed"] == 5


def test_a_stage_that_keeps_failing_gets_its_bounded_repairs_and_no_more(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Property 4: the retry bound is the `range`, not the budget.

    One repair is configured, the ceiling has room for many calls, and the
    stage still makes exactly two attempts before the failure propagates.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    broken = LLMError(
        "provider output did not validate against the requested schema",
        details={"provider": "fake", REPAIRABLE_OUTPUT: True},
        raw_output="{}",
    )
    service = transcript_service(
        broken,
        broken,
        broken,
        attempts=1,
        flow_max_provider_calls_per_run=500,
        llm_budget_enforced=False,
    )

    with pytest.raises(AppError):
        service.reconstruct(db_session, project_id=project_id)

    assert len(chunks) > 1, "the fixture has more chunks than the attempts made"
    assert len(calls_of(service)) == 2, "one attempt and one repair, as configured"


def test_a_transport_failure_keeps_its_diagnosis(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Property 5: a wider ceiling must not swallow why a call failed."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    service = transcript_service(
        LLMError("the connection dropped", details={"provider": "fake"}),
        attempts=0,
        flow_max_provider_calls_per_run=500,
    )

    with pytest.raises(AppError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert "connection dropped" in exc.value.message
    assert exc.value.details.get("provider") == "fake"
    # Where it stopped and whether it can be picked up, both still attached.
    assert exc.value.details["batches_total"] > 1
    assert exc.value.details["batches_completed"] == 0
    assert "failure_kind" in exc.value.details


# --- 3. one spending policy ------------------------------------------------------


@pytest.mark.parametrize("enforced", [True, False])
@pytest.mark.parametrize("transcript", [True, False])
def test_the_call_ceiling_follows_the_deployment_policy(enforced: bool, transcript: bool) -> None:
    """Property 7: it is governed exactly like the other ceilings, not apart."""
    settings = Settings(_env_file=None, llm_budget_enforced=enforced)

    limit = RunBudget.from_settings(settings, transcript=transcript)

    assert limit.enforce_calls is enforced
    assert limit.enforce_output_tokens is enforced


def test_test_generation_uses_the_same_policy_for_both_ceilings() -> None:
    """Property 7, on the path that builds its own budget."""
    service = TestGenerationService(
        provider=None, settings=Settings(_env_file=None, llm_budget_enforced=True)
    )

    limit = service._new_budget()

    assert limit.enforce_calls is True
    assert limit.enforce_output_tokens is True


def test_an_unenforced_ceiling_measures_without_refusing() -> None:
    """Property 7: accounting is never what gets turned off."""
    limit = RunBudget(max_calls=1, max_output_tokens=100, enforce_calls=False)

    for index in range(4):
        limit.reserve(purpose=f"call-{index}", max_output_tokens=10)

    assert limit.calls_made == 4
    assert limit.to_metrics()["calls_made"] == 4


# --- 4. test generation ----------------------------------------------------------


def test_the_coverage_pass_is_not_priced_out_by_the_generation_ceiling(
    db_session: Session,
) -> None:
    """Property 3: a planned coverage pass is planned work, not a retry.

    `testgen_max_provider_calls_per_run` is the generation-and-repair pair and
    says so. A pass that closes a named coverage gap is decided by the audit,
    bounded by `testgen_max_gap_fill_passes`, and used to be skipped as
    unaffordable whenever the pair had been spent.
    """
    seeded = seed_approved(db_session)
    extra = qa_cases_for_screen(seeded, FIXTURE_SCREEN_IDS[0], count=6)[-1]
    extra["test_id"] = "QA-GAP-001"
    extra["title"] = "Covers the remaining documented evidence"
    service = TestGenerationService(
        provider=FakeProvider(valid_suite_payload(seeded), {"qa": [extra], "developer": []}),
        settings=Settings(
            _env_file=None,
            testgen_max_provider_calls_per_run=1,
            testgen_max_qa_cases_per_screen=10,
            llm_budget_enforced=True,
        ),
    )

    limit = service._new_budget()

    # One call for the generation, and the bounded pass on top of it - the
    # setting itself is untouched and still says "single call, no repair".
    assert limit.max_calls == 1
    assert limit.planned_calls == Settings(_env_file=None).testgen_max_gap_fill_passes
    assert limit.call_ceiling == 1 + limit.planned_calls
    assert limit.calls_remaining > 1


def test_no_repair_is_still_no_repair(db_session: Session) -> None:
    """Property 4: `testgen_max_provider_calls_per_run=1` disables repair.

    The documented meaning of the setting, and the one thing the wider ceiling
    could plausibly have broken: the gate used to read `calls_remaining`, which
    now carries the coverage pass. It reads the setting instead.
    """
    seeded = seed_approved(db_session)
    service = TestGenerationService(
        provider=FakeProvider({"qa": [], "developer": []}, repeat_last=True),
        settings=Settings(
            _env_file=None,
            testgen_max_provider_calls_per_run=1,
            llm_budget_enforced=False,
        ),
    )

    with pytest.raises(AppError):
        service.generate(db_session, project_id=seeded.project_id)

    purposes = [call.purpose for call in service.provider.calls]
    assert purposes == [PURPOSE], "no repair was bought"
    assert REPAIR_PURPOSE not in purposes
    assert MAX_REPAIR_ATTEMPTS == 1, "the loop bound itself is unchanged"
