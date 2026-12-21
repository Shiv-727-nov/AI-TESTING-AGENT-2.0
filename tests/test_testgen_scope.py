"""Input scope and output cardinality for test generation (M5).

The fix for three truncated live runs, the last of which was the expensive one:
the initial call produced an oversized suite, the service classified it as
repairable, and the repair — asked for the same artifact plus corrections —
itself hit `MAX_TOKENS` at 15,985/16,000. Two full-price generations, no suite.
Under a fixed LLM budget that is the worst available outcome.

Three mechanisms now prevent it, and this module tests all three:

* **input scope.** The catalogue is the approved flow's own cited segments, not
  every segment the project happens to hold. The real scope holds 281 segments
  while the approved flow cites 139; the other 142 are evidence for nothing the
  flow says, and sending them invited cases for behaviour the flow does not
  represent.
* **output cardinality.** QA coverage is owed **per screen** — every screen in
  the approved flow needs at least 5 QA cases, so an 11-screen flow owes at
  least 55 — bounded above by 8 QA cases per screen, 12 developer cases and
  100 cases in total, plus per-case shape caps (6 QA steps, 5 developer
  assertions). All enforced deterministically, and nothing is ever truncated
  after the fact. A configuration whose total cannot hold the coverage its
  flow requires is refused before the provider is called at all.
* **classification.** A size or shape overrun raises `TestSuiteSizeError`,
  which is deliberately **not** repairable, and it is checked *before* every
  repairable gate. An artifact that was already too large can never buy a
  second equally large call.

The repair round itself survives for appropriate failures — unknown screen
references, missing case kinds, uncited cases — but the live configuration
spends one provider call, so a test that wants to see a repair opts in through
`REPAIR_ENABLED`.

Two tests reproduce the **real approved flow's shape** — 11 screens, 89 rules,
139 cited segments, 281 project segments — and one reproduces the **real
oversized suite** that caused the third failure.

**No provider is called anywhere in this file.** `FakeProvider` only.
"""

import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import (
    AppError,
    LLMError,
    TestSuiteSizeError,
    TestSuiteValidationError,
)
from app.models import Document, SourceSegment
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import SourceType
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.prompt import DEFAULT_SUITE_LIMITS, SuiteLimits
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    QA_CASES_PER_SCREEN,
    Seeded,
    approve_flow,
    explicit,
    seed_approved,
    seed_project,
    suite_referencing_an_absent_screen,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=settings(**overrides))


#: Enables the repair round. The live default is one provider call, so a test
#: that wants to observe a repair has to opt in — and size failures never
#: repair at any setting.
REPAIR_ENABLED = {
    "testgen_max_provider_calls_per_run": 2,
    # Two calls at the 16,000 per-call ceiling. The per-run guard is not
    # relaxed here, it is sized: a run that may make two calls must be able to
    # afford both, and `test_enabling_repair_is_a_configuration_change_not_a_
    # code_change` in the truncation module pins that arithmetic.
    "testgen_max_output_tokens_per_run": 32_000,
}


def repairing_service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    """A service configured to afford one repair call."""
    return service(provider, **{**REPAIR_ENABLED, **overrides})


#: The fixture flow's two screens at 5 QA cases each, plus 2 developer cases.
#: Derived, because the per-screen rule makes the suite's size a function of
#: the flow rather than a number to restate.
EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN
EXPECTED_DEVELOPER_COUNT = 2


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def versions_for(db_session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        db_session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == project_id)
        ).scalars()
    )


def add_unrelated_segments(
    db_session: Session, project_id: uuid.UUID, count: int, *, marker: str
) -> list[str]:
    """Segments in the project that the approved flow never cites.

    A second document, so they are genuinely part of the project's scope and
    would be loaded by any "all the project's segments" query.
    """
    document = Document(
        project_id=project_id,
        filename=f"{marker}.pdf",
        source_type=SourceType.PDF,
        storage_path=f"storage/uploads/{marker}.pdf",
        metadata_={"adapter": "pdf", "origin": "unrelated"},
    )
    db_session.add(document)
    db_session.flush()

    from app.core.ids import make_segment_id

    ids: list[str] = []
    for ordinal in range(1, count + 1):
        seg = make_segment_id(document.id, ordinal)
        ids.append(seg)
        db_session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=seg,
                text=f"{marker} requirement {ordinal}: unrelated to the approved flow.",
                source_type=SourceType.PDF,
                ordinal=ordinal,
                metadata_={},
            )
        )
    db_session.flush()
    return ids


# --- input scope: only what the approved flow cites --------------------------------


def test_only_approved_flow_referenced_segments_enter_the_prompt(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 10: a project may hold unrelated segments; they stay out."""
    unrelated = add_unrelated_segments(db_session, seeded.project_id, 12, marker="billing")
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    prompt = provider.last_call.prompt
    for seg in seeded.segment_ids:
        assert f"[{seg}]" in prompt, f"the flow cites {seg}; it must be catalogued"
    for seg in unrelated:
        assert seg not in prompt, f"{seg} is unrelated and must not be catalogued"


def test_unrelated_segment_text_never_reaches_the_prompt(
    db_session: Session, seeded: Seeded
) -> None:
    """Not just the IDs: the words would invite cases of their own."""
    add_unrelated_segments(db_session, seeded.project_id, 5, marker="refunds")
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    assert "refunds requirement" not in provider.last_call.prompt


def test_the_catalogue_header_counts_only_the_relevant_segments(
    db_session: Session, seeded: Seeded
) -> None:
    add_unrelated_segments(db_session, seeded.project_id, 20, marker="noise")
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    assert "SOURCE SEGMENTS (5)" in provider.last_call.prompt


def test_a_flow_citing_a_subset_catalogues_only_that_subset(db_session: Session) -> None:
    """The approved flow drives the scope even within one document."""
    project_id, document_id, segment_ids = seed_project(db_session)
    flow = Flow.model_validate(
        {
            "name": "Narrow",
            "screens": [
                {
                    "screen_id": "login",
                    "name": "Login",
                    "source_refs": [explicit(segment_ids[0])],
                }
            ],
            "source_refs": [explicit(segment_ids[2])],
        }
    )
    approve_flow(db_session, project_id, flow)

    # One screen, so the suite owes `QA_CASES_PER_SCREEN` cases for it and no
    # more: a case for the fixture's `dashboard` would name a screen this flow
    # does not declare.
    payload = valid_suite_payload(
        Seeded(
            project_id=project_id,
            document_id=document_id,
            segment_ids=segment_ids,
            approved_version_id=uuid.uuid4(),
            approved_version_no=1,
            flow=flow,
        ),
        screens=("login",),
    )
    assert len(payload["qa"]) == QA_CASES_PER_SCREEN
    # The suite may only cite what the flow cited, so re-point every ref.
    for case in payload["qa"]:
        case["screen_id"] = "login"
        case["source_refs"] = [explicit(segment_ids[0])]
    for case in payload["developer"]:
        case["screen_id"] = None
        case["source_refs"] = [explicit(segment_ids[2])]

    provider = FakeProvider(payload)
    service(provider).generate(db_session, project_id=project_id)

    prompt = provider.last_call.prompt
    assert "SOURCE SEGMENTS (2)" in prompt
    assert f"[{segment_ids[0]}]" in prompt
    assert f"[{segment_ids[2]}]" in prompt
    for omitted in (segment_ids[1], segment_ids[3], segment_ids[4]):
        assert omitted not in prompt


def test_a_segment_cited_many_times_is_catalogued_once(db_session: Session, seeded: Seeded) -> None:
    """Requirement 4: deduplicated. The fixture flow cites seg 1 five times."""
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    catalogue = provider.last_call.prompt.split("SOURCE SEGMENTS")[1]
    assert catalogue.count(f"[{seeded.seg(1)}]") == 1


def test_the_catalogue_order_is_stable_and_deterministic(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 4: stable order, run after run."""
    add_unrelated_segments(db_session, seeded.project_id, 7, marker="mixed")
    first = FakeProvider(valid_suite_payload(seeded))
    second = FakeProvider(valid_suite_payload(seeded))
    service(first).generate(db_session, project_id=seeded.project_id)
    service(second).generate(db_session, project_id=seeded.project_id)

    assert first.last_call.prompt == second.last_call.prompt
    positions = [first.last_call.prompt.index(f"[{seg}]") for seg in seeded.segment_ids]
    assert positions == sorted(positions), "ordinal order, as loaded"


def test_an_unrelated_segment_cannot_be_cited_by_a_generated_test(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 8, and the consequence of narrowing the allowed set.

    The prompt tells the model to cite only the catalogue, so validating
    against a wider set would accept what the prompt forbade.
    """
    unrelated = add_unrelated_segments(db_session, seeded.project_id, 3, marker="offscope")
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [explicit(unrelated[0])]

    provider = FakeProvider.always(payload)
    # `testgen_source_ref_enum_max=0` keeps the POST-GENERATION validator as the
    # gate under test. Since `app.testgen.references`, a small catalogue is also
    # sent to the provider as an `enum`, which refuses a foreign ID one layer
    # earlier - a better guard, and covered by
    # `tests/test_testgen_reference_contract.py`. This test is about the
    # validator, so it pins the configuration in which the validator is what
    # answers.
    with pytest.raises(Exception) as exc:
        service(provider, testgen_source_ref_enum_max=0).generate(
            db_session, project_id=seeded.project_id
        )

    assert "traceability" in str(exc.value).lower()
    assert versions_for(db_session, seeded.project_id) == []


def test_the_repair_does_not_broaden_the_scope_back_to_the_project(
    db_session: Session, seeded: Seeded
) -> None:
    """The second call sees the same narrow catalogue as the first.

    Opts into the two-call configuration, because the live default spends one.
    """
    unrelated = add_unrelated_segments(db_session, seeded.project_id, 9, marker="wide")
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = []  # rejected, so a repair is issued

    provider = FakeProvider(payload, valid_suite_payload(seeded))
    repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    repair = provider.calls[1].prompt
    assert "SOURCE SEGMENTS (5)" in repair
    for seg in unrelated:
        assert seg not in repair


def test_the_run_records_both_segment_counts(db_session: Session, seeded: Seeded) -> None:
    """So the input-token figure in `llm_calls` is explainable afterwards."""
    from app.models import ProcessingRun

    add_unrelated_segments(db_session, seeded.project_id, 11, marker="audit")
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    summary = db_session.get(ProcessingRun, response.processing_run_id).input_summary
    assert summary["segment_count"] == 5
    assert summary["project_segment_count"] == 16


def test_a_flow_citing_nothing_the_project_still_holds_is_refused(
    db_session: Session, seeded: Seeded
) -> None:
    """The stale-citation case, reached the only way it can actually arise.

    A flow citing a segment the project does not own cannot be *approved* —
    `FlowApprovalService` validates traceability, and `unknown_segment` applies
    whatever the origin. So the state only occurs when segments are removed
    after approval, which is what this does. The intersection then yields an
    empty catalogue, and the refusal names both counts so the diagnosis is
    "the approved flow's evidence is gone", not "nothing was ingested".
    """
    db_session.execute(
        sa.delete(SourceSegment).where(SourceSegment.document_id == seeded.document_id)
    )
    db_session.flush()

    from app.core.errors import AppError

    provider = FakeProvider()
    with pytest.raises(AppError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert "no source segments" in exc.value.message
    assert exc.value.details["project_segment_count"] == 0
    assert exc.value.details["flow_cited_segment_count"] == 5
    assert provider.call_count == 0


def test_segments_the_flow_no_longer_cites_narrow_the_catalogue(
    db_session: Session, seeded: Seeded
) -> None:
    """A partially stale flow narrows rather than raising."""
    db_session.execute(sa.delete(SourceSegment).where(SourceSegment.segment_id == seeded.seg(4)))
    db_session.flush()

    payload = valid_suite_payload(seeded)
    # Several cases cited the now-deleted segment — the fixture spreads its
    # citations across the five, so it is no longer only QA-003. Re-point every
    # one of them at a surviving segment; the point of the test is the
    # catalogue, not which segment a case happens to cite.
    stale = seeded.seg(4)
    for case in (*payload["qa"], *payload["developer"]):
        case["source_refs"] = [
            explicit(seeded.seg(1)) if ref["segment_id"] == stale else ref
            for ref in case["source_refs"]
        ]

    provider = FakeProvider(payload)
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert "SOURCE SEGMENTS (4)" in provider.last_call.prompt
    assert seeded.seg(4) not in provider.last_call.prompt
    assert response.status.value == "succeeded"


# --- output cardinality ------------------------------------------------------------


def test_the_default_limits_are_the_agreed_numbers() -> None:
    """The agreed numbers, now expressed per screen rather than per suite.

    The absolute 24/12/36 caps this replaces could not say what the product
    requires: 24 QA cases satisfied them whether they covered eleven screens or
    one. So the QA requirement is a floor *per screen* and the suite minimum is
    derived from the flow — the arithmetic the last assertion pins.
    """
    configured = settings()
    assert configured.testgen_min_qa_cases_per_screen == 5
    assert configured.testgen_max_qa_cases_per_screen == 8
    assert configured.testgen_min_developer_cases == 1
    assert configured.testgen_max_developer_cases == 12
    assert configured.testgen_max_total_cases == 100
    assert configured.testgen_max_qa_steps == 6
    assert configured.testgen_max_developer_assertions == 5
    assert DEFAULT_SUITE_LIMITS == SuiteLimits(
        min_qa_per_screen=5,
        max_qa_per_screen=8,
        min_developer=1,
        max_developer=12,
        max_total=100,
        max_qa_steps=6,
        max_developer_assertions=5,
    )
    # The requirement the numbers exist to serve: the real approved flow has 11
    # screens, so it owes 55 QA cases, and the 100-case total can hold them.
    assert DEFAULT_SUITE_LIMITS.required_qa(11) == 55
    assert DEFAULT_SUITE_LIMITS.required_total(11) == 56
    assert DEFAULT_SUITE_LIMITS.satisfiable_for(11) is True


def test_the_prompt_states_the_coverage_requirement_as_numbers(
    db_session: Session, seeded: Seeded
) -> None:
    """The lever two rounds of qualitative instructions did not provide.

    Still a number, but now the one the product asks for: the per-screen floor,
    and the suite minimum computed from this flow's screen count. The fixture
    flow has two screens, so 2 x 5 = 10.
    """
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    system = provider.last_call.system or ""
    assert "Every screen in the APPROVED FLOW needs at least 5 QA cases" in system
    assert "This flow has 2 screens" in system
    assert "at least 10 QA cases" in system
    assert "at least 1 developer case" in system
    assert "At least 5 for EVERY screen" in system
    assert "10 at minimum across this flow's 2 screens" in system
    # The ceilings, stated alongside the floors.
    assert "8 QA cases per screen (16 across this flow)" in system
    assert "12 developer cases, and 100 cases in total" in system


def test_the_prompt_still_forbids_padding_the_count(db_session: Session, seeded: Seeded) -> None:
    """The anti-filler instructions survive the floor, and must.

    A floor plus "write more cases" is an invitation to pad, which would buy
    the count at the cost of the coverage it is supposed to measure. The old
    "stop as soon as the useful coverage is represented" clause is deliberately
    gone — it is what let a live run stop after the QA section — so the
    guard-rails are now grouping (rule 14) and the explicit ban on
    near-duplicates in rule 17.
    """
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    system = provider.last_call.system or ""
    assert "Those are floors, not targets to stop at" in system
    assert "Group, do not duplicate" in system
    assert "two cases that differ only by data are a duplicate, not coverage" in system
    assert "never pad a screen with near-duplicates" in system
    assert "do not invent behaviour" in system or "Do not invent behaviour" in system


def test_the_prompt_states_the_per_case_shape_limits(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    system = provider.last_call.system or ""
    assert "at most 6 `steps`" in system
    assert "at most 5 `assertions`" in system
    assert "one or two `source_refs`" in system
    assert "put the setup in `preconditions`" in system


def test_the_prompt_limits_follow_the_configured_ones(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded, per_screen=3))
    service(
        provider,
        testgen_min_qa_cases_per_screen=3,
        testgen_max_qa_cases_per_screen=4,
        testgen_min_developer_cases=2,
        testgen_max_developer_cases=8,
        testgen_max_total_cases=15,
    ).generate(db_session, project_id=seeded.project_id)

    system = provider.last_call.system or ""
    assert "needs at least 3 QA cases" in system
    assert "at least 6 QA cases" in system, "2 screens x 3"
    assert "at least 2 developer case" in system
    assert "4 QA cases per screen (8 across this flow)" in system
    assert "8 developer cases, and 15 cases in total" in system


def test_a_configuration_that_cannot_cover_the_flow_is_refused_before_any_call(
    db_session: Session, seeded: Seeded
) -> None:
    """Arithmetic the service must not pay a provider to discover.

    `max_total` is an absolute backstop while the QA minimum scales with the
    flow, so the two can contradict: this flow owes 2 x 5 + 1 = 11 cases and
    the total is set to 6. No suite could satisfy both, so the run is refused
    before the prompt is even built — and critically, before the call is made.
    """
    provider = FakeProvider(valid_suite_payload(seeded))

    with pytest.raises(AppError) as exc:
        service(provider, testgen_max_total_cases=6).generate(
            db_session, project_id=seeded.project_id
        )

    assert "cannot satisfy this flow's screen coverage" in exc.value.message
    assert exc.value.details["screen_count"] == 2
    assert exc.value.details["min_qa_cases_per_screen"] == 5
    assert exc.value.details["required_total_cases"] == 11
    assert exc.value.details["max_total_cases"] == 6
    assert provider.call_count == 0, "an impossible configuration costs nothing"
    assert versions_for(db_session, seeded.project_id) == []


def test_too_many_qa_cases_is_a_validation_failure(db_session: Session, seeded: Seeded) -> None:
    """The QA ceiling is per screen, so the suite ceiling scales with the flow.

    Two screens at 8 each allows 16; 18 is over it. No configuration override
    is needed any more — the defaults bound the suite relative to the flow.
    """
    oversized = _suite_with(seeded, qa=18, developer=1)
    provider = FakeProvider.always(oversized)

    with pytest.raises(TestSuiteSizeError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["case_counts"]["qa"] == 18
    assert exc.value.details["case_limits"]["qa"] == 16
    assert exc.value.details["case_limits"]["qa_per_screen"] == 8
    assert any("18 QA cases" in line for line in exc.value.problems)
    assert any("8 per screen across 2 screens" in line for line in exc.value.problems)


def test_a_suite_at_exactly_the_per_screen_minimum_is_accepted(
    db_session: Session, seeded: Seeded
) -> None:
    """The floor is attainable: 5 QA cases for each of the two screens pass.

    The control for the three tests below. Adding a per-screen *ceiling* must
    not make the per-screen *floor* harder to satisfy, so the suite the product
    requires as a minimum is asserted to still go through untouched.
    """
    payload = valid_suite_payload(seeded, per_screen=QA_CASES_PER_SCREEN)
    provider = FakeProvider(payload)

    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.status.value == "succeeded"
    assert response.test_suite_version.qa_count == EXPECTED_QA_COUNT
    assert response.test_suite_version.developer_count == EXPECTED_DEVELOPER_COUNT
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_one_screen_over_its_maximum_is_rejected_though_the_total_is_not(
    db_session: Session, seeded: Seeded
) -> None:
    """The gap the aggregate check could not see.

    11 QA cases on `login` and 5 on `dashboard` is 16 in total — *exactly* the
    aggregate allowance for a two-screen flow (8 x 2), so `exceeded_by` has
    nothing to say — while `login` sits three cases past the per-screen ceiling
    the prompt states. Before this check the suite was accepted.

    `dashboard` is deliberately left at 5: inside the ceiling and on the floor,
    so the rejection has to be attributable to `login` alone.
    """
    payload = _suite_with(seeded, qa=16, developer=2)
    for index, case in enumerate(payload["qa"]):
        case["screen_id"] = "login" if index < 11 else "dashboard"
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteSizeError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    details = exc.value.details
    # The aggregate bound is intact and was not what failed.
    assert details["case_counts"]["qa"] == 16
    assert details["case_limits"]["qa"] == 16
    assert details["case_limits"]["qa_per_screen"] == 8

    # 4. the offending screen, named with its count
    assert details["screens_above_maximum"] == {"login": 11}
    assert details["qa_cases_by_screen"] == {"dashboard": 5, "login": 11}
    assert exc.value.problems == [
        (
            "screen 'login' has 11 QA case(s); at most 8 are allowed for one "
            "screen. Combine related checks on that screen into single cases "
            "rather than deleting coverage, and do not move cases onto another "
            "screen to fit — a case counts for the screen it starts on."
        )
    ]

    # ... and the screen that was within its maximum is not accused of anything
    assert "dashboard" not in details["screens_above_maximum"]
    assert not any("'dashboard'" in line for line in exc.value.problems)

    # nothing persisted, and the run says why
    from app.models import ProcessingRun

    assert versions_for(db_session, seeded.project_id) == []
    run = db_session.execute(
        sa.select(ProcessingRun).where(ProcessingRun.project_id == seeded.project_id)
    ).scalar_one()
    assert run.status.value == "failed"
    assert run.test_case_version_id is None
    assert run.error_details["code"] == "test_suite_size_error"
    assert run.error_details["details"]["screens_above_maximum"] == {"login": 11}


def test_a_screen_over_its_maximum_buys_no_repair_call(db_session: Session, seeded: Seeded) -> None:
    """The repair policy is unchanged: this is a size failure, so it is final.

    A screen past its ceiling is the same disease as a suite past its total —
    the model wrote more than was asked for — and re-asking with a *larger*
    prompt is how one 16,000-token generation became two. The repair round is
    enabled here, so the single call is the classification doing its job and
    not merely the one-call live budget.

    Being *short* on a screen is the opposite problem and stays repairable;
    `test_a_coverage_shortfall_is_repairable_unlike_an_oversize` pins that.
    """
    payload = _suite_with(seeded, qa=16, developer=2)
    for index, case in enumerate(payload["qa"]):
        case["screen_id"] = "login" if index < 11 else "dashboard"
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteSizeError) as exc:
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert TestGenerationService._is_repairable(exc.value) is False
    assert provider.call_count == 1, "the over-full screen bought no second call"
    assert provider.purposes == ["test_generation"]
    assert versions_for(db_session, seeded.project_id) == []


def test_a_screen_at_exactly_its_maximum_is_accepted(db_session: Session, seeded: Seeded) -> None:
    """The ceiling is inclusive, like every other cap here.

    8 and 8 is both screens exactly at the maximum, and 16 exactly at the
    aggregate allowance. Nothing is trimmed and nothing is rejected.
    """
    payload = _suite_with(seeded, qa=16, developer=2)
    response = service(FakeProvider(payload)).generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.qa_count == 16
    stored = versions_for(db_session, seeded.project_id)[0]
    assert len(TestSuite.model_validate(stored.artifact).qa) == 16, "no case was trimmed"


def test_the_per_screen_ceiling_counts_only_that_screens_cases() -> None:
    """Unit-level, because the counting rule is the whole subject.

    A case counts for the screen it names, so one screen's overrun cannot be
    excused by another screen's headroom, and developer cases — which may set
    no `screen_id` at all — are not counted here.
    """
    limits = DEFAULT_SUITE_LIMITS

    assert limits.overfull_screens({"login": 8, "dashboard": 8}) == []
    assert limits.overfull_screens({"login": 9, "dashboard": 1}) != []
    # Reported per screen, in screen order, and only for the ones over.
    problems = limits.overfull_screens({"login": 11, "dashboard": 5, "cart": 20})
    assert len(problems) == 2
    assert "screen 'cart' has 20 QA case(s)" in problems[0]
    assert "screen 'login' has 11 QA case(s)" in problems[1]
    # A lowered ceiling binds; a raised one does not.
    assert SuiteLimits(max_qa_per_screen=20).overfull_screens({"cart": 20}) == []


def test_the_per_screen_ceiling_follows_the_configured_one(
    db_session: Session, seeded: Seeded
) -> None:
    """Operator-tunable, like every other limit, and the floor moves with it."""
    payload = _suite_with(seeded, qa=8, developer=2)  # 4 per screen
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteSizeError) as exc:
        service(
            provider,
            testgen_min_qa_cases_per_screen=2,
            testgen_max_qa_cases_per_screen=3,
        ).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["case_limits"]["qa_per_screen"] == 3
    assert exc.value.details["screens_above_maximum"] == {"dashboard": 4, "login": 4}
    assert any("at most 3 are allowed for one screen" in line for line in exc.value.problems)


def test_a_suite_inside_the_caps_but_short_on_a_screen_is_rejected(
    db_session: Session, seeded: Seeded
) -> None:
    """The failure the absolute caps could not express, now caught.

    Eight QA cases — the most any one screen may carry — all of them on
    `login`, so `dashboard` has none. Every size bound is satisfied: 8 is
    inside the 16 this two-screen flow allows and inside the per-screen ceiling
    of 8. The old 24/12/36 caps accepted a suite like this without comment.

    The diagnosis is per screen, naming the shortfall rather than only the
    total, because "add cases for dashboard" is what a repair has to act on.
    """
    payload = _suite_with(
        seeded, qa=DEFAULT_SUITE_LIMITS.max_qa_per_screen, developer=2, screens=("login",)
    )
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteValidationError) as exc:
        service(provider).generate(db_session, project_id=seeded.project_id)

    details = exc.value.details
    assert not isinstance(exc.value, TestSuiteSizeError), "short, not oversized"
    assert details["min_qa_cases_per_screen"] == 5
    assert details["required_qa_cases"] == 10
    assert details["qa_case_count"] == 8, "the total was never the problem"
    assert details["qa_cases_by_screen"] == {"login": 8, "dashboard": 0}
    assert details["screens_below_minimum"] == {"dashboard": 0}
    assert details["uncovered_screens"] == ["dashboard"]
    assert any("'dashboard' has 0 QA case(s)" in line for line in exc.value.problems)
    assert versions_for(db_session, seeded.project_id) == []


def test_a_screen_below_the_minimum_counts_only_its_own_cases(
    db_session: Session, seeded: Seeded
) -> None:
    """Four on one screen is short even when the suite as a whole is not.

    A case counts for a screen only when its `screen_id` *is* that screen, so
    coverage cannot be bought by piling cases onto a neighbour, and developer
    cases — which may set no `screen_id` at all — never count towards it.
    """
    payload = valid_suite_payload(seeded)
    # Move one of dashboard's five onto login: 6 and 4, still 10 in total.
    moved = next(c for c in payload["qa"] if c["screen_id"] == "dashboard")
    moved["screen_id"] = "login"

    with pytest.raises(TestSuiteValidationError) as exc:
        service(FakeProvider.always(payload)).generate(db_session, project_id=seeded.project_id)

    details = exc.value.details
    assert details["qa_cases_by_screen"] == {"login": 6, "dashboard": 4}
    assert details["screens_below_minimum"] == {"dashboard": 4}
    assert details["uncovered_screens"] == [], "4 is short, but not absent"


def test_a_coverage_shortfall_is_repairable_unlike_an_oversize(
    db_session: Session, seeded: Seeded
) -> None:
    """Asking for *more* coverage is worth a second call; asking again for a
    suite that was already too big is not.

    So the two rejections are classified in opposite directions, and this pins
    both halves at once: the short suite is re-asked and the corrected one is
    accepted.
    """
    short = _suite_with(
        seeded, qa=DEFAULT_SUITE_LIMITS.max_qa_per_screen, developer=2, screens=("login",)
    )
    provider = FakeProvider(short, valid_suite_payload(seeded))

    response = repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert provider.purposes == ["test_generation", "test_generation_repair"]
    assert response.status.value == "succeeded"
    assert response.test_suite_version.qa_count == EXPECTED_QA_COUNT
    # The repair prompt named the screen that was short, not just the total.
    assert "'dashboard' has 0 QA case(s)" in provider.calls[1].prompt
    assert "every screen needs at least 5" in provider.calls[1].prompt


def test_too_many_developer_cases_is_a_validation_failure(
    db_session: Session, seeded: Seeded
) -> None:
    provider = FakeProvider.always(_suite_with(seeded, qa=1, developer=3))

    with pytest.raises(TestSuiteSizeError) as exc:
        service(provider, testgen_max_developer_cases=2).generate(
            db_session, project_id=seeded.project_id
        )

    assert exc.value.details["case_counts"]["developer"] == 3
    assert any("3 developer cases" in line for line in exc.value.problems)


def test_too_many_cases_in_total_is_a_validation_failure(
    db_session: Session, seeded: Seeded
) -> None:
    """The total binds even when neither per-kind cap does.

    Lowered limits, chosen so the configuration is still *satisfiable*: at 2
    QA cases per screen this flow needs 2 x 2 + 1 = 5 cases, which 8 can hold.
    6 QA cases (3 per screen, exactly the per-screen ceiling) plus 3 developer
    cases break neither per-kind cap and still overrun the total.
    """
    provider = FakeProvider.always(_suite_with(seeded, qa=6, developer=3))

    with pytest.raises(TestSuiteSizeError) as exc:
        service(
            provider,
            testgen_min_qa_cases_per_screen=2,
            testgen_max_qa_cases_per_screen=3,
            testgen_max_developer_cases=5,
            testgen_max_total_cases=8,
        ).generate(db_session, project_id=seeded.project_id)

    problems = exc.value.problems
    assert exc.value.details["case_counts"]["total"] == 9
    assert any("9 cases in total" in line for line in problems)
    assert not any("QA cases; the maximum" in line for line in problems)
    assert not any("developer cases; the maximum" in line for line in problems)


def test_a_suite_at_the_limit_is_accepted(db_session: Session, seeded: Seeded) -> None:
    """The cap is inclusive: exactly at it is fine.

    At the defaults that is 8 QA cases for each of the two screens and 12
    developer cases — 28 of a 100-case total, with every screen at its
    per-screen ceiling rather than its floor.
    """
    provider = FakeProvider(_suite_with(seeded, qa=16, developer=12))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.qa_count == 16
    assert response.test_suite_version.developer_count == 12


def test_an_oversized_suite_fails_without_buying_a_repair(
    db_session: Session, seeded: Seeded
) -> None:
    """The fix for the third live failure, stated as a test.

    A generation that overran its caps must not spend a second full-price call
    "repairing" an artifact that was already too big — that is exactly what
    turned one truncated 16,000-token call into two.

    The repair round is *enabled* here, so this proves the exclusion is the
    classification and not merely the single-call budget.
    """
    provider = FakeProvider.always(_suite_with(seeded, qa=17, developer=1))

    with pytest.raises(TestSuiteSizeError):
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1, "the oversized suite bought no second call"
    assert versions_for(db_session, seeded.project_id) == []


def test_an_oversize_failure_is_not_classified_as_repairable() -> None:
    """`TestSuiteSizeError` subclasses the repairable type, so order matters."""
    size = TestSuiteSizeError("too big", problems=["x"])
    structural = TestSuiteValidationError("unknown screen", problems=["x"])

    assert isinstance(size, TestSuiteValidationError)
    assert TestGenerationService._is_repairable(size) is False
    assert TestGenerationService._is_repairable(structural) is True


def test_an_overlong_qa_case_fails_without_a_repair(db_session: Session, seeded: Seeded) -> None:
    """Over-long cases are the same disease, so the same classification."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["steps"] = [{"action": f"Step {n}"} for n in range(9)]
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteSizeError) as exc:
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["overlong_cases"] == [{"path": "qa[0]", "steps": 9}]
    assert any("9 steps" in line for line in exc.value.problems)
    assert provider.call_count == 1
    assert versions_for(db_session, seeded.project_id) == []


def test_an_overlong_developer_case_fails_without_a_repair(
    db_session: Session, seeded: Seeded
) -> None:
    payload = valid_suite_payload(seeded)
    payload["developer"][0]["assertions"] = [f"assert {n}" for n in range(7)]
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteSizeError) as exc:
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["overlong_cases"] == [{"path": "developer[0]", "assertions": 7}]
    assert provider.call_count == 1


def test_a_case_at_the_shape_limit_is_accepted(db_session: Session, seeded: Seeded) -> None:
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["steps"] = [{"action": f"Step {n}"} for n in range(6)]
    payload["developer"][0]["assertions"] = [f"assert {n}" for n in range(5)]

    response = service(FakeProvider(payload)).generate(db_session, project_id=seeded.project_id)
    assert response.status.value == "succeeded"


def test_size_is_checked_before_anything_repairable(db_session: Session, seeded: Seeded) -> None:
    """Order is the mechanism, not an accident.

    This suite is both oversized *and* cites an unknown screen. If the
    repairable gate ran first the run would spend a second call on an artifact
    that was already too large — which is precisely the failure being fixed.
    So size wins, and the error is the non-repairable one.
    """
    payload = _suite_with(seeded, qa=17, developer=1)
    payload["qa"][1]["screen_id"] = "nowhere"
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteSizeError) as exc:
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert exc.value.details["case_counts"]["qa"] == 17
    # The screen problem is not reported: the suite never reached that gate.
    assert "unknown_screen_ids" not in exc.value.details
    assert provider.call_count == 1


def test_a_structural_failure_still_uses_the_repair_round(
    db_session: Session, seeded: Seeded
) -> None:
    """Requirement 4: the capability survives for appropriate failures."""
    provider = FakeProvider(suite_referencing_an_absent_screen(seeded), valid_suite_payload(seeded))
    response = repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert provider.purposes == ["test_generation", "test_generation_repair"]
    assert response.status.value == "succeeded"


def test_the_oversize_failure_is_recorded_on_the_run(db_session: Session, seeded: Seeded) -> None:
    """Requirement 11: the ProcessingRun records the failure."""
    from app.models import ProcessingRun

    provider = FakeProvider.always(_suite_with(seeded, qa=17, developer=1))
    with pytest.raises(TestSuiteSizeError):
        service(provider).generate(db_session, project_id=seeded.project_id)

    run = db_session.execute(
        sa.select(ProcessingRun).where(ProcessingRun.project_id == seeded.project_id)
    ).scalar_one()
    assert run.status.value == "failed"
    assert run.test_case_version_id is None
    assert run.error_details["code"] == "test_suite_size_error"
    assert run.error_details["details"]["case_counts"]["qa"] == 17
    assert run.error_details["details"]["case_limits"]["qa"] == 16
    assert run.input_summary["provider_calls"] == 1


def test_both_kinds_are_still_required_alongside_the_caps(
    db_session: Session, seeded: Seeded
) -> None:
    """A one-sided suite fails whatever the caps say, and buys no repair."""
    provider = FakeProvider.always(_suite_with(seeded, qa=2, developer=0))

    with pytest.raises(LLMError):
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []


def test_nonsensical_limits_are_a_programming_error() -> None:
    """Every limit counts cases, so none of them can be zero."""
    for bad in (
        {"min_qa_per_screen": 0},
        {"max_qa_per_screen": 0},
        {"min_developer": 0},
        {"max_developer": 0},
        {"max_total": 0},
        {"max_qa_steps": 0},
        {"max_developer_assertions": 0},
    ):
        with pytest.raises(ValueError, match="every suite limit must be >= 1"):
            SuiteLimits(**bad)


def test_a_ceiling_below_its_own_floor_is_a_programming_error() -> None:
    """The pairs have to be orderable, or no suite could satisfy both."""
    with pytest.raises(ValueError, match="is below min_qa_per_screen"):
        SuiteLimits(min_qa_per_screen=5, max_qa_per_screen=4)
    with pytest.raises(ValueError, match="is below min_developer"):
        SuiteLimits(min_developer=3, max_developer=2)


def test_one_cap_may_be_lowered_without_restating_the_others() -> None:
    """A total above what the per-kind caps allow never binds; not an error."""
    limits = SuiteLimits(min_qa_per_screen=3, max_qa_per_screen=3, max_developer=30)
    # Two screens at 3 QA cases each allows 6.
    assert limits.exceeded_by(qa=7, developer=1, screen_count=2) != []
    assert limits.exceeded_by(qa=6, developer=30, screen_count=2) == []


def test_the_audit_row_records_the_cap_the_call_was_given(
    db_session: Session, seeded: Seeded
) -> None:
    from app.models import LLMCall

    provider = FakeProvider(valid_suite_payload(seeded))
    service(provider).generate(db_session, project_id=seeded.project_id)

    call = db_session.execute(
        sa.select(LLMCall).where(LLMCall.project_id == seeded.project_id)
    ).scalar_one()
    assert call.request_metadata["case_limit_total"] == 100
    assert call.request_metadata["screen_count"] == 2

    # The run records the per-screen requirement the call was made under, which
    # is what makes a stored suite's coverage auditable after the fact.
    from app.models import ProcessingRun

    run = db_session.execute(
        sa.select(ProcessingRun).where(ProcessingRun.project_id == seeded.project_id)
    ).scalar_one()
    assert run.input_summary["case_limits"] == {
        "min_qa_per_screen": 5,
        "max_qa_per_screen": 8,
        "required_qa_cases": 10,
        "min_developer": 1,
        "max_developer": 12,
        "max_total": 100,
    }


def _suite_with(
    s: Seeded,
    *,
    qa: int,
    developer: int,
    screens: tuple[str, ...] = FIXTURE_SCREEN_IDS,
) -> dict[str, object]:
    """A valid suite with exactly `qa` + `developer` cases, all traceable.

    The QA cases are dealt round-robin across `screens`, so a suite of N is
    spread over the flow rather than piled onto one screen. That matters for
    every test here that expects the suite to be *accepted*: coverage is owed
    per screen, so a suite comfortably inside its size caps is still rejected
    when a screen has fewer than `min_qa_per_screen` cases. Where a test
    expects rejection on size the distribution is irrelevant — `_check_size`
    runs first — but it is kept uniform so one helper serves both.
    """
    base = valid_suite_payload(s)
    template_qa, template_dev = base["qa"][0], base["developer"][0]

    built_qa = []
    for index in range(qa):
        case = dict(template_qa)
        case["test_id"] = f"QA-{index + 1:03d}"
        case["screen_id"] = screens[index % len(screens)]
        # Distinct cases, not N copies of one. The helper used to clone the
        # template outright, which the duplicate gate correctly reads as one
        # test written N times - and a suite of identical cases was never what
        # these size tests meant to measure. The data and the outcome vary per
        # case, which is what N distinct cases look like.
        case["title"] = f"{template_qa['title']} ({index + 1})"
        case["expected_result"] = f"{template_qa['expected_result']} [{index + 1}]"
        case["steps"] = [
            {**step, "test_data": f"{step['test_data']}-{index + 1}"}
            if step.get("test_data")
            else dict(step)
            for step in template_qa["steps"]
        ]
        built_qa.append(case)

    built_dev = []
    for index in range(developer):
        case = dict(template_dev)
        case["test_id"] = f"UT-{index + 1:03d}"
        built_dev.append(case)

    return {"qa": built_qa, "developer": built_dev}


# --- the real approved flow's shape ------------------------------------------------


#: The live approved flow's shape, which is what decides the catalogue size.
REAL_SCREENS = 11
REAL_RULES = 89
REAL_CITED_SEGMENTS = 139


def _real_shape_flow(segment_ids: list[str]) -> dict[str, object]:
    """A flow with the live artifact's shape: 11 screens, 89 rules, 139 refs.

    Built rather than copied: the live artifact is 4,000 tokens of prose that
    would pin nothing this test is about. What matters is the *shape* — how many
    screens, how many rules, and how many distinct segments they cite between
    them — because that is what decides the catalogue size.

    Citations are drawn from the first `REAL_CITED_SEGMENTS` ids, cycling, so
    they repeat across claims exactly as real ones do; the last rule carries any
    id the cycle did not reach, so the distinct count is exact.
    """
    cited = segment_ids[:REAL_CITED_SEGMENTS]
    assert len(cited) == REAL_CITED_SEGMENTS, "not enough segments to build the shape"
    supply = iter(cited * 40)

    # 11 screens, each citing one segment and carrying 5 rules, is 55 rules.
    screens = [
        {
            "screen_id": f"screen-{index:02d}",
            "name": f"Screen {index}",
            "elements": [],
            "actions": [],
            "rules": [
                {
                    "rule_id": f"r-s{index:02d}-{n}",
                    "description": f"Screen {index} rule {n}",
                    "source_refs": [explicit(next(supply))],
                }
                for n in range(5)
            ],
            "source_refs": [explicit(next(supply))],
        }
        for index in range(1, REAL_SCREENS + 1)
    ]
    screen_rules = sum(len(screen["rules"]) for screen in screens)

    # The rest at flow level, so the totals are exactly the live ones.
    flow_rules = [
        {
            "rule_id": f"r-flow-{n}",
            "description": f"Flow rule {n}",
            "source_refs": [explicit(next(supply))],
        }
        for n in range(REAL_RULES - screen_rules - 1)
    ]

    # One rule carries whatever the cycle has not cited yet, so the distinct
    # count lands on exactly 139 however the arithmetic above divides up.
    used = {
        ref["segment_id"] for claim in [*screens, *flow_rules] for ref in claim["source_refs"]
    } | {
        ref["segment_id"]
        for screen in screens
        for rule in screen["rules"]
        for ref in rule["source_refs"]
    }
    remaining = [seg for seg in cited if seg not in used]
    flow_rules.append(
        {
            "rule_id": "r-flow-remainder",
            "description": "Carries the citations the other claims did not reach",
            "source_refs": [explicit(seg) for seg in remaining] or [explicit(cited[0])],
        }
    )

    return {
        "name": "ShopSphere (real shape)",
        "screens": screens,
        "navigation": [],
        "rules": flow_rules,
        "source_refs": [],
    }


def test_the_real_approved_flow_shape_catalogues_139_of_281_segments(db_session: Session) -> None:
    """The offline regression for the live failure's own numbers.

    281 segments in the project, 139 cited by the approved flow, 11 screens, 89
    rules. The prompt must carry 139 — not 281.
    """
    project_id, _document_id, segment_ids = seed_project(db_session)
    extra = add_unrelated_segments(db_session, project_id, 276, marker="bulk")
    all_ids = list(segment_ids) + extra
    assert len(all_ids) == 281

    flow = Flow.model_validate(_real_shape_flow(all_ids))
    assert len(flow.screens) == REAL_SCREENS
    assert len(flow.rules) + sum(len(screen.rules) for screen in flow.screens) == REAL_RULES
    assert len(flow.referenced_segment_ids()) == REAL_CITED_SEGMENTS

    from app.models.enums import ArtifactOrigin

    approve_flow(db_session, project_id, flow, origin=ArtifactOrigin.HUMAN_EDITED)

    cited = sorted(flow.referenced_segment_ids())
    # 11 screens x 5 QA cases = the 55 this flow owes. Each case names the
    # screen it starts on and cites a segment the flow actually cited, so the
    # suite is the smallest *legal* one for this shape — which is the point:
    # the real approved flow's coverage requirement is 55, not 1.
    qa_cases = [
        {
            "test_id": f"QA-{screen:02d}-{n:02d}",
            "title": f"Screen {screen} check {n}",
            "category": ("positive", "validation", "negative", "edge", "business_rule")[n - 1],
            "screen_id": f"screen-{screen:02d}",
            "steps": [{"action": "Open the screen"}],
            "expected_result": "The screen behaves as the flow states",
            "assertions": [
                {"assertion": "the stated outcome holds", "verification_method": "screen text"}
            ],
            "behavior_support": "derived",
            "objective": "verifies the behaviour the approved flow states for this screen",
            "application_area": "some area",
            "test_level": "UI",
            "priority": "high" if n == 1 else "medium",
            # A case claiming `high` owes impact, likelihood and a rationale
            # since the v19 gate; the others do not.
            # Required-and-nullable in the generation contract, so the key is
            # always present; null is correct for a case that owes none.
            "risk": (
                {
                    "impact": "the screen is part of the approved flow",
                    "likelihood": "medium",
                    "rationale": "the flow states the rule this case checks",
                }
                if n == 1
                else None
            ),
            "source_refs": [explicit(cited[(screen * 5 + n) % len(cited)])],
        }
        for screen in range(1, REAL_SCREENS + 1)
        for n in range(1, QA_CASES_PER_SCREEN + 1)
    ]
    assert len(qa_cases) == REAL_SCREENS * QA_CASES_PER_SCREEN == 55
    payload = {
        "qa": qa_cases,
        "developer": [
            {
                "test_id": "UT-001",
                "title": "Rule evaluator honours the flow rule",
                "component": "Rules",
                "function_under_test": "evaluate",
                "framework": "pytest",
                "setup": [],
                "assertions": ["evaluate(...) is True"],
                "mocks_needed": [],
                "screen_id": None,
                "source_refs": [explicit(cited[1])],
            }
        ],
    }
    provider = FakeProvider(payload)
    response = service(provider).generate(db_session, project_id=project_id)

    prompt = provider.last_call.prompt
    assert "SOURCE SEGMENTS (139)" in prompt, "the catalogue must be the flow's 139"
    assert "SOURCE SEGMENTS (281)" not in prompt

    uncited = set(all_ids) - set(cited)
    assert len(uncited) == 142
    for omitted in sorted(uncited)[:25]:
        assert omitted not in prompt

    from app.models import ProcessingRun

    summary = db_session.get(ProcessingRun, response.processing_run_id).input_summary
    assert summary["segment_count"] == 139
    assert summary["project_segment_count"] == 281

    # The coverage arithmetic this shape exists to pin, recorded on the run and
    # reflected in the stored suite: 11 screens, 55 QA cases required.
    assert summary["screen_count"] == REAL_SCREENS
    assert summary["case_limits"]["min_qa_per_screen"] == QA_CASES_PER_SCREEN
    assert summary["case_limits"]["required_qa_cases"] == 55
    assert response.test_suite_version.qa_count == 55
    assert response.test_suite_version.developer_count == 1

    # And the prompt asked for exactly that, in the model's own terms.
    assert "This flow has 11 screens" in (provider.last_call.system or "")
    assert "at least 55 QA cases" in (provider.last_call.system or "")


def test_the_real_shape_prompt_is_materially_smaller_than_the_whole_project(
    db_session: Session,
) -> None:
    """The saving this fix is for, measured rather than asserted by faith."""
    from app.llm.pricing import estimate_text_tokens
    from app.testgen.prompt import PromptContext, build_test_suite_prompt
    from app.testgen.service import _segment_payload

    project_id, _, segment_ids = seed_project(db_session)
    extra = add_unrelated_segments(db_session, project_id, 276, marker="bulk2")
    all_ids = list(segment_ids) + extra

    flow = Flow.model_validate(_real_shape_flow(all_ids))
    rows = list(
        db_session.execute(
            sa.select(SourceSegment)
            .join(Document, Document.id == SourceSegment.document_id)
            .where(Document.project_id == project_id)
            .order_by(Document.created_at, Document.id, SourceSegment.ordinal)
        ).scalars()
    )
    payloads = [_segment_payload(row) for row in rows]
    cited = flow.referenced_segment_ids()
    narrow = [p for p in payloads if p.segment_id in cited]

    context = PromptContext(project_name="ShopSphere")
    whole = build_test_suite_prompt(context, flow, payloads)
    scoped = build_test_suite_prompt(context, flow, narrow)

    def tokens(prompt: object) -> int:
        return estimate_text_tokens(prompt.system + prompt.user, chars_per_token=4)

    assert scoped.segment_count == REAL_CITED_SEGMENTS
    assert whole.segment_count == 281
    # Materially smaller, not merely smaller: the 142 uncited segments were a
    # third of the input budget on the real run.
    assert tokens(scoped) < 0.8 * tokens(whole)


# --- nothing here called a provider ------------------------------------------------


def test_the_happy_path_still_succeeds_unchanged(db_session: Session, seeded: Seeded) -> None:
    provider = FakeProvider(valid_suite_payload(seeded))
    response = service(provider).generate(db_session, project_id=seeded.project_id)

    assert response.status.value == "succeeded"
    assert response.test_suite_version.qa_count == EXPECTED_QA_COUNT
    assert response.test_suite_version.developer_count == EXPECTED_DEVELOPER_COUNT
    assert response.traceability.ok
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_the_approved_flow_is_not_mutated_by_the_narrowing(
    db_session: Session, seeded: Seeded
) -> None:
    import json

    from app.models import FlowVersion

    add_unrelated_segments(db_session, seeded.project_id, 4, marker="untouched")
    version = db_session.get(FlowVersion, seeded.approved_version_id)
    before = json.dumps(version.artifact, sort_keys=True)

    service(FakeProvider(valid_suite_payload(seeded))).generate(
        db_session, project_id=seeded.project_id
    )

    db_session.expire(version)
    assert json.dumps(version.artifact, sort_keys=True) == before
    assert seeded.flow.referenced_segment_ids() == set(seeded.segment_ids)


def test_the_stored_suite_still_round_trips(db_session: Session, seeded: Seeded) -> None:
    payload = valid_suite_payload(seeded)
    service(FakeProvider(payload)).generate(db_session, project_id=seeded.project_id)

    stored = versions_for(db_session, seeded.project_id)[0]
    assert TestSuite.model_validate(stored.artifact) == TestSuite.model_validate(payload)


# --- the actual failure mode, reproduced -------------------------------------------


def oversized_suite_like_the_live_run(s: Seeded) -> dict[str, object]:
    """A suite the size the real generation produced against the default caps.

    The live run wrote toward one case per proposition across an 11-screen flow
    carrying 89 rules — over 150 cases. Against this two-screen fixture that
    same behaviour is 120 QA and 30 developer cases: every case individually
    valid, fully traceable and attached to a real screen, the suite as a whole
    far past what was asked for. It breaks all three caps at once — the
    per-screen QA ceiling (16 across two screens), the 12-case developer
    ceiling and the 100-case total.

    Deliberately *valid in every other respect*, including per-screen coverage:
    60 cases per screen is well over the floor. If anything else were wrong the
    test could not tell "size short-circuited the repairable gates" from
    "nothing was repairable anyway".
    """
    return _suite_with(s, qa=120, developer=30)


def test_the_live_oversized_suite_fails_on_the_first_call(
    db_session: Session, seeded: Seeded
) -> None:
    """The regression for the third live failure, end to end.

    Validation detects the size problem, the provider is called exactly once,
    no repair call is made, no `TestCaseVersion` is written, and the
    `ProcessingRun` records the diagnosis.

    The repair round is **enabled** here, so the single call is the
    classification doing its job and not merely the one-call budget.
    """
    from app.models import LLMCall, ProcessingRun

    payload = oversized_suite_like_the_live_run(seeded)
    assert len(payload["qa"]) == 120 and len(payload["developer"]) == 30
    provider = FakeProvider.always(payload)

    with pytest.raises(TestSuiteSizeError) as exc:
        repairing_service(provider).generate(db_session, project_id=seeded.project_id)

    # 1. validation detected the size problem, on every dimension it breaks
    details = exc.value.details
    assert details["case_counts"] == {"qa": 120, "developer": 30, "total": 150}
    assert details["case_limits"]["qa"] == 16, "8 per screen across 2 screens"
    assert details["case_limits"]["qa_per_screen"] == 8
    assert details["case_limits"]["developer"] == 12
    assert details["case_limits"]["total"] == 100
    # Three aggregate caps, plus the per-screen ceiling for each of the two
    # screens carrying 60 cases: every bound it breaks, reported at once.
    assert len(exc.value.problems) == 5
    assert details["qa_cases_by_screen"] == {"login": 60, "dashboard": 60}
    assert details["screens_above_maximum"] == {"login": 60, "dashboard": 60}

    # 2. exactly one provider call, and 3. no repair call
    assert provider.call_count == 1
    assert provider.purposes == ["test_generation"]

    # 4. no TestCaseVersion
    assert versions_for(db_session, seeded.project_id) == []

    # 5. the run records the failure
    run = db_session.execute(
        sa.select(ProcessingRun).where(ProcessingRun.project_id == seeded.project_id)
    ).scalar_one()
    assert run.status.value == "failed"
    assert run.test_case_version_id is None
    assert run.error_message == "generated test suite exceeds its size limits"
    assert run.error_details["code"] == "test_suite_size_error"
    assert run.input_summary["provider_calls"] == 1

    # ... and the audit shows one call, which is the cost actually incurred
    calls = list(
        db_session.execute(
            sa.select(LLMCall).where(LLMCall.project_id == seeded.project_id)
        ).scalars()
    )
    assert len(calls) == 1
    assert calls[0].purpose == "test_generation"


def test_the_live_oversized_suite_would_have_been_traceable(
    db_session: Session, seeded: Seeded
) -> None:
    """Guards the fixture: the suite is rejected for its size and nothing else.

    Raise the caps above it and the same payload is accepted, which is what
    makes the previous test's single call attributable to the size gate.
    """
    provider = FakeProvider(oversized_suite_like_the_live_run(seeded))
    response = service(
        provider,
        # 60 QA cases per screen across two screens is the 120 the payload
        # carries; the floor of 5 per screen is untouched.
        testgen_max_qa_cases_per_screen=60,
        testgen_max_developer_cases=30,
        testgen_max_total_cases=150,
    ).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1
    assert response.traceability.ok
    assert response.test_suite_version.qa_count == 120
