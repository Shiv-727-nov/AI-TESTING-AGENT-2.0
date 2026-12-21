"""Generating tests for part of a large flow, and refusing what cannot be asked.

**The arithmetic that blocked a real flow.** `testgen_min_qa_cases_per_screen` (5)
scales the required suite with the flow; `testgen_max_total_cases` (100) is an
absolute backstop; and the response has an output ceiling (16,000). Together they
mean one request can cover at most fifteen screens - and a long PDF reconstructs
to far more. The service already refused such a request before paying for it,
which was right, but the only remedies on offer were to raise the backstop until
one response had to carry hundreds of cases, or to abandon the flow.

Two things are pinned here:

* a caller may name the screens it wants covered, and everything downstream -
  the prompt, the limits, the coverage gate, traceability - judges the suite
  against exactly that, with the scope recorded on the stored version so a
  partial suite can never be read as covering the whole flow;
* an impossible request is refused with the way forward in the refusal, and
  without a provider call.

Offline: `FakeProvider` throughout.
"""

from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError

# Aliased: pytest would try to collect a class named `Test*`, and the ORM row
# has an `__init__`. The same convention the other suites here use.
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.schemas.flow import Flow
from app.testgen.prompt import SuiteLimits
from app.testgen.selection import (
    SCOPE_SCREEN_SUBSET,
    SCOPE_WHOLE_FLOW,
    CoverageScope,
    partition_screens,
    scope_flow_to_screens,
)
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    developer_cases,
    explicit,
    qa_cases_for_screen,
    seed_approved,
)


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service_with(payload: dict[str, Any], **overrides: Any) -> TestGenerationService:
    """A service whose provider answers `payload` however often it is asked.

    `repeat_last` because the quality gate may ask once for a repair, and these
    tests are about the scope of a request rather than about how many attempts
    it took - a test that pinned the call count here would fail whenever an
    unrelated gate changed its mind.
    """
    return TestGenerationService(
        provider=FakeProvider(payload, repeat_last=True),
        settings=settings_for(**overrides),
    )


# --- narrowing a flow -------------------------------------------------------------


def wide_flow(screen_count: int, segment_id: str) -> Flow:
    """A valid flow of `screen_count` screens, chained by navigation."""
    cite = [explicit(segment_id)]
    screens = [
        {
            "screen_id": f"screen-{index:02d}",
            "name": f"Screen {index}",
            "elements": [
                {
                    "element_id": f"el-{index}",
                    "label": f"Field {index}",
                    "element_type": "field",
                    "source_refs": cite,
                }
            ],
            "actions": [
                {
                    "action_id": f"act-{index}",
                    "description": f"Do {index}",
                    "element_id": f"el-{index}",
                    "source_refs": cite,
                }
            ],
            "rules": [],
            "source_refs": cite,
        }
        for index in range(screen_count)
    ]
    navigation = [
        {
            "from_screen_id": f"screen-{index:02d}",
            "to_screen_id": f"screen-{index + 1:02d}",
            "action_id": f"act-{index}",
            "source_refs": cite,
        }
        for index in range(screen_count - 1)
    ]
    return Flow.model_validate(
        {
            "name": "Wide",
            "entry_screen_id": "screen-00",
            "screens": screens,
            "navigation": navigation,
            "rules": [],
            "source_refs": cite,
        }
    )


def test_narrowing_keeps_only_the_named_screens_in_the_flow_s_own_order() -> None:
    """The request's order carries no meaning and must not be taken.

    Taking it would make two requests for the same screens produce different
    prompts, and therefore different suites, for no reason a reviewer could see.
    """
    flow = wide_flow(5, "seg_aaaaaa_0001")

    narrowed, scope = scope_flow_to_screens(flow, ["screen-03", "screen-01"])

    assert [s.screen_id for s in narrowed.screens] == ["screen-01", "screen-03"]
    assert scope.kind == SCOPE_SCREEN_SUBSET
    assert scope.covered_screen_ids == ("screen-01", "screen-03")
    assert scope.uncovered_screen_ids == ("screen-00", "screen-02", "screen-04")
    assert scope.partial is True


def test_an_edge_to_an_unselected_screen_is_dropped_not_dangled() -> None:
    """A narrowed flow has to satisfy the same `Flow` contract as any other.

    An edge whose far end is out of scope cannot be tested from this suite, and
    keeping it would make the narrowed flow fail its own reference check.
    """
    flow = wide_flow(4, "seg_aaaaaa_0001")

    narrowed, _ = scope_flow_to_screens(flow, ["screen-01", "screen-02"])

    assert [(e.from_screen_id, e.to_screen_id) for e in narrowed.navigation] == [
        ("screen-01", "screen-02")
    ]


def test_the_entry_screen_is_cleared_when_it_is_out_of_scope() -> None:
    """A statement, not a loss.

    This suite does not start at the application's entry point. Inventing a new
    entry screen would assert something the approved flow never said.
    """
    flow = wide_flow(4, "seg_aaaaaa_0001")

    kept, _ = scope_flow_to_screens(flow, ["screen-00", "screen-01"])
    dropped, _ = scope_flow_to_screens(flow, ["screen-02"])

    assert kept.entry_screen_id == "screen-00"
    assert dropped.entry_screen_id is None


def test_an_unknown_screen_is_refused_with_the_available_ids() -> None:
    """A typo must not quietly produce a suite about a smaller flow."""
    flow = wide_flow(3, "seg_aaaaaa_0001")

    with pytest.raises(AppError) as exc:
        scope_flow_to_screens(flow, ["screen-01", "screen-99"])

    assert exc.value.details["unknown_screen_ids"] == ["screen-99"]
    assert "screen-01" in exc.value.details["available_screen_ids"]


def test_an_empty_subset_is_refused() -> None:
    """Indistinguishable in intent from "the whole flow", so not guessed at."""
    with pytest.raises(AppError):
        scope_flow_to_screens(wide_flow(3, "seg_aaaaaa_0001"), [])


def test_a_whole_flow_scope_names_every_screen() -> None:
    """So an old stored row with no scope and a new whole-flow row read alike."""
    scope = CoverageScope.whole(wide_flow(3, "seg_aaaaaa_0001"))

    assert scope.kind == SCOPE_WHOLE_FLOW
    assert scope.partial is False
    assert scope.uncovered_screen_ids == ()
    assert len(scope.covered_screen_ids) == 3


def test_the_partition_is_contiguous_and_covers_every_screen() -> None:
    """Adjacent screens are the ones whose edges survive narrowing together."""
    parts = partition_screens([f"s{i}" for i in range(7)], max_screens=3)

    assert parts == (("s0", "s1", "s2"), ("s3", "s4", "s5"), ("s6",))
    assert [screen for part in parts for screen in part] == [f"s{i}" for i in range(7)]


# --- the limits, and what a refusal now tells you --------------------------------


def test_the_limits_report_the_largest_flow_they_can_satisfy() -> None:
    """The arithmetic the refusal used to leave the reader to do."""
    limits = SuiteLimits(
        min_qa_per_screen=5,
        max_qa_per_screen=8,
        min_developer=1,
        max_developer=12,
        max_total=100,
        max_qa_steps=6,
        max_developer_assertions=6,
    )

    assert limits.max_screens() == 19
    assert limits.satisfiable_for(19) is True
    assert limits.satisfiable_for(20) is False


def test_a_case_count_that_cannot_fit_one_response_is_refused_too() -> None:
    """The half of the check that did not exist.

    100 cases at 200 output tokens each is 20,000, against a 16,000-token
    ceiling. The count check passes and the suite still cannot be written - and
    the only way to discover that was to pay for the truncation.
    """
    limits = SuiteLimits(
        min_qa_per_screen=5,
        max_qa_per_screen=8,
        min_developer=1,
        max_developer=12,
        max_total=100,
        max_qa_steps=6,
        max_developer_assertions=6,
    )

    assert limits.fits_output_ceiling(15, max_output_tokens=16_000, tokens_per_case=200)
    assert not limits.fits_output_ceiling(19, max_output_tokens=16_000, tokens_per_case=200)
    assert limits.max_screens_for_output(max_output_tokens=16_000, tokens_per_case=200) == 15


def test_an_impossible_request_is_refused_with_a_partition_and_no_call(
    db_session: Session,
) -> None:
    """The remedy travels with the refusal.

    "Raise `testgen_max_total_cases`" was the only hint, and it was rarely the
    right answer: raising it makes one response carry a suite it cannot write.
    """
    seeded = seed_approved(db_session)
    flow = wide_flow(40, seeded.seg(1))
    from tests.testgen_fixtures import approve_flow

    approve_flow(db_session, seeded.project_id, flow)
    provider = FakeProvider()
    service = TestGenerationService(provider=provider, settings=settings_for())

    with pytest.raises(AppError) as exc:
        service.generate(db_session, project_id=seeded.project_id)

    details = exc.value.details
    assert provider.calls == [], "nothing was asked"
    assert details["nothing_was_spent"] is True
    assert details["screen_count"] == 40
    assert details["max_screens_per_request"] == 15
    assert details["suggested_request_count"] == 3
    assert [len(part) for part in details["suggested_screen_subsets"]] == [15, 15, 10]
    assert details["estimated_output_tokens_required"] > details["max_output_tokens"]


# --- generating against a subset --------------------------------------------------


def subset_payload(seeded: Any, screen_id: str) -> dict[str, Any]:
    """The smallest legal suite for a one-screen subset."""
    return {
        "qa": qa_cases_for_screen(seeded, screen_id, count=5),
        "developer": developer_cases(seeded, count=1),
    }


def test_a_subset_request_generates_and_records_what_it_covers(
    db_session: Session,
) -> None:
    """A partial suite that says so, on the version itself.

    Not only on the processing run: a reviewer approving a suite, an exporter
    rendering it and a later generation reading its parent all see the version
    row, and none of them should have to join a run to find out whether the
    whole flow was covered.
    """
    seeded = seed_approved(db_session)
    screen = seeded.flow.screens[0].screen_id
    service = service_with(subset_payload(seeded, screen))

    response = service.generate(db_session, project_id=seeded.project_id, screen_ids=[screen])

    assert response.coverage_scope is not None
    assert response.coverage_scope.kind == SCOPE_SCREEN_SUBSET
    assert response.coverage_scope.partial is True
    assert response.coverage_scope.covered_screen_ids == [screen]
    assert response.coverage_scope.uncovered_screen_ids == [
        s.screen_id for s in seeded.flow.screens[1:]
    ]

    stored = db_session.get(SuiteVersionRow, response.test_suite_version.id)
    assert stored is not None
    assert stored.generation_scope is not None
    assert stored.generation_scope["kind"] == SCOPE_SCREEN_SUBSET
    assert stored.generation_scope["covered_screen_ids"] == [screen]


def test_a_whole_flow_request_is_recorded_as_whole_flow(db_session: Session) -> None:
    """The default is unchanged, and now says what it is."""
    from tests.testgen_fixtures import valid_suite_payload

    seeded = seed_approved(db_session)
    service = service_with(valid_suite_payload(seeded))

    response = service.generate(db_session, project_id=seeded.project_id)

    assert response.coverage_scope is not None
    assert response.coverage_scope.kind == SCOPE_WHOLE_FLOW
    assert response.coverage_scope.partial is False
    stored = db_session.get(SuiteVersionRow, response.test_suite_version.id)
    assert stored is not None and stored.generation_scope["partial"] is False


def test_the_prompt_carries_only_the_selected_screens(db_session: Session) -> None:
    """The point of narrowing: a smaller, cheaper, more focused request."""
    seeded = seed_approved(db_session)
    first, second = (s.screen_id for s in seeded.flow.screens[:2])
    service = service_with(subset_payload(seeded, first))

    service.generate(db_session, project_id=seeded.project_id, screen_ids=[first])

    prompt = service.provider.calls[0].prompt  # type: ignore[attr-defined]
    # The screen *declarations*, not every mention of a word: a selected
    # screen's own evidence may well talk about a screen that is out of scope,
    # and censoring the evidence would be the opposite of traceable.
    assert f"[{first}]" in prompt
    assert f"[{second}]" not in prompt, "an unselected screen is not described to the model"


def test_a_case_about_an_unselected_screen_is_refused(db_session: Session) -> None:
    """Narrowing tightens the gate rather than loosening it.

    Under a whole-flow request this case would have been accepted; against a
    subset the screen it names is not in the flow the suite is judged by.
    """
    seeded = seed_approved(db_session)
    first, second = (s.screen_id for s in seeded.flow.screens[:2])
    payload = {
        "qa": [
            *qa_cases_for_screen(seeded, first, count=5),
            *qa_cases_for_screen(seeded, second, count=1),
        ],
        "developer": developer_cases(seeded, count=1),
    }
    service = service_with(payload)

    from app.core.errors import TestSuiteValidationError

    with pytest.raises(TestSuiteValidationError):
        service.generate(db_session, project_id=seeded.project_id, screen_ids=[first])


def test_a_subset_can_be_disabled_by_configuration(db_session: Session) -> None:
    """An operator who wants whole-flow-only generation can have it."""
    seeded = seed_approved(db_session)
    screen = seeded.flow.screens[0].screen_id
    provider = FakeProvider()
    service = TestGenerationService(
        provider=provider, settings=settings_for(testgen_allow_screen_subset=False)
    )

    with pytest.raises(AppError) as exc:
        service.generate(db_session, project_id=seeded.project_id, screen_ids=[screen])

    assert exc.value.details["setting"] == "TESTGEN_ALLOW_SCREEN_SUBSET"
    assert provider.calls == []


def test_an_unknown_screen_in_a_request_costs_nothing(db_session: Session) -> None:
    """Refused at load time, before the prompt is built or a call is made."""
    seeded = seed_approved(db_session)
    provider = FakeProvider()
    service = TestGenerationService(provider=provider, settings=settings_for())

    with pytest.raises(AppError):
        service.generate(
            db_session, project_id=seeded.project_id, screen_ids=["screen-does-not-exist"]
        )

    assert provider.calls == []


# --- the read-only preflight ------------------------------------------------------


def test_the_preflight_answers_both_questions_without_a_call(
    db_session: Session,
) -> None:
    """ "Will this be accepted?" and "what would it cost?", for free."""
    seeded = seed_approved(db_session)
    provider = FakeProvider()
    service = TestGenerationService(provider=provider, settings=settings_for())

    report = service.preflight(db_session, project_id=seeded.project_id)

    assert provider.calls == []
    assert report.project_id == seeded.project_id
    assert report.flow_version_id == seeded.approved_version_id
    assert report.screen_count == len(seeded.flow.screens)
    assert report.screen_ids == [s.screen_id for s in seeded.flow.screens]
    assert report.satisfiable is True
    assert report.max_screens_per_request == 15
    assert report.planned_calls == 2, "a generation and its one allowed repair"
    assert report.estimated_cost > 0
    assert report.cost_basis == "application_estimated_not_provider_billed"
    assert report.suggested_screen_subsets == [], "a whole-flow request already fits"


def test_the_preflight_suggests_subsets_for_a_flow_that_will_not_fit(
    db_session: Session,
) -> None:
    """The answer to "then how do I test this flow?", before anything is spent."""
    seeded = seed_approved(db_session)
    from tests.testgen_fixtures import approve_flow

    approve_flow(db_session, seeded.project_id, wide_flow(40, seeded.seg(1)))
    service = TestGenerationService(provider=FakeProvider(), settings=settings_for())

    report = service.preflight(db_session, project_id=seeded.project_id)

    assert report.satisfiable is False
    assert report.screen_count == 40
    assert [len(part) for part in report.suggested_screen_subsets] == [15, 15, 10]
    assert report.required_total_cases == 201


def test_the_preflight_and_the_gate_cannot_disagree(db_session: Session) -> None:
    """Same limits, same arithmetic, so a preflight is never a false promise."""
    seeded = seed_approved(db_session)
    from tests.testgen_fixtures import approve_flow, valid_suite_payload

    approve_flow(db_session, seeded.project_id, seeded.flow)
    service = TestGenerationService(
        provider=FakeProvider(valid_suite_payload(seeded)), settings=settings_for()
    )

    report = service.preflight(db_session, project_id=seeded.project_id)
    assert report.satisfiable is True

    # And the generation it promised would be accepted is accepted.
    response = service.generate(db_session, project_id=seeded.project_id)
    assert response.test_suite_version.version_no >= 1


def test_an_old_version_without_a_scope_reads_as_whole_flow(db_session: Session) -> None:
    """Existing rows are correct as they stand, with no backfill.

    Before a subset could be asked for, a generation covered the whole approved
    flow - which is exactly what `NULL` is defined to mean here.
    """
    from app.models.enums import ArtifactOrigin
    from app.schemas.testing import TestSuite
    from app.testgen.versioning import append_version
    from tests.testgen_fixtures import valid_suite_payload

    seeded = seed_approved(db_session)
    suite = TestSuite.model_validate(valid_suite_payload(seeded))
    version = append_version(
        db_session,
        project_id=seeded.project_id,
        suite=suite,
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:legacy",
    )

    assert version.generation_scope is None
    assert SCOPE_WHOLE_FLOW == "whole_flow", "the documented meaning of NULL"


# --- over HTTP --------------------------------------------------------------------


def test_the_preflight_endpoint_resolves_and_costs_nothing(db_session: Session) -> None:
    """A literal path segment beside `tests/versions/{n}` - easy to shadow.

    Worth a test of its own: a route that silently resolved to the current-suite
    handler would answer 404 for a project that has no suite yet, which is
    exactly when the preflight is most useful.
    """
    from fastapi.testclient import TestClient

    from app.db import get_db
    from app.main import create_app

    seeded = seed_approved(db_session)
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as client:
        response = client.get(f"/api/v1/projects/{seeded.project_id}/tests/preflight")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["satisfiable"] is True
    assert body["screen_count"] == len(seeded.flow.screens)
    assert body["max_screens_per_request"] == 15


def test_a_generation_request_can_name_its_screens_over_http(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The subset reaches the service from the request body, unchanged."""
    from fastapi.testclient import TestClient

    from app.api.v1.tests import get_testgen_service
    from app.db import get_db
    from app.main import create_app

    seeded = seed_approved(db_session)
    screen = seeded.flow.screens[0].screen_id
    service = service_with(subset_payload(seeded, screen))

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_testgen_service] = lambda: service
    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/projects/{seeded.project_id}/tests", json={"screen_ids": [screen]}
        )
    app.dependency_overrides.clear()

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["coverage_scope"]["kind"] == SCOPE_SCREEN_SUBSET
    assert body["coverage_scope"]["covered_screen_ids"] == [screen]
    # The cost checkpoint travels with the step that just finished.
    assert body["budget"] is not None
    assert body["budget"]["cost_basis"] == "application_estimated_not_provider_billed"


def test_the_generation_entry_point_opens_a_budget_context(db_session: Session) -> None:
    """The same property on the other paid entry point.

    `TestGenerationService.generate` is the only other place a run begins, so it
    is the only other place a context has to be opened. A regression here would
    stop the per-project and per-run ceilings applying to generation while
    leaving the deployment total working - a guard that looks intact and is not.
    """
    from app.llm.context import current_budget_context

    seeded = seed_approved(db_session)
    screen = seeded.flow.screens[0].screen_id
    payload = subset_payload(seeded, screen)
    seen: list[Any] = []

    def record(**_: Any) -> Any:
        context = current_budget_context()
        seen.append((context.project_id if context else None, context.stage if context else None))
        return payload

    service = TestGenerationService(
        provider=FakeProvider(record, repeat_last=True), settings=settings_for()
    )
    service.generate(db_session, project_id=seeded.project_id, screen_ids=[screen])

    assert seen
    assert all(entry == (seeded.project_id, "test_generation") for entry in seen), seen
