"""Human review of a generated test suite (M6).

The editing half of the workflow M5 left open: **generate -> retrieve -> edit
-> approve -> export**. Three things are worth pinning about an edit path, and
this module is organised around them.

*It is deterministic.* No provider, no prompt, no tokens — a reviewer's edit is
accepted or refused by rules, and the same edit against the same parent always
produces the same verdict. Asserted directly rather than assumed.

*It protects what the AI established.* A surviving case may not quietly lose
the citations it had, and no case may point at a screen the flow this suite is
**pinned** to does not declare — the flow its lineage was generated against,
not whatever happens to be approved now.

*It is a draft operation, not an assertion.* The per-screen minimum, the size
caps and the M5.2 quality gate are deliberately NOT applied to a save: a
reviewer deleting a redundant case, or leaving a precondition half-written,
must not lose the edit. Those bars are re-applied at approval, and
`tests/test_testgen_approval.py` pins that they really are.

**No provider is called anywhere in this file.** `FakeProvider` only, and one
test proves the review path cannot reach one even by accident.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import (
    NotFoundError,
    TestSuiteValidationError,
    TraceabilityError,
    VersionConflictError,
)
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.schemas.testing import TestSuite
from app.testgen.flow_pin import pinned_flow
from app.testgen.review_service import DEFAULT_ACTOR, TestSuiteReviewService
from app.testgen.schemas import TestSuiteEditRequest
from tests.testgen_fixtures import (
    FIXTURE_SCREEN_IDS,
    QA_CASES_PER_SCREEN,
    Seeded,
    explicit,
    generate_suite,
    inferred,
    seed_approved,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")

EXPECTED_QA_COUNT = len(FIXTURE_SCREEN_IDS) * QA_CASES_PER_SCREEN


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


@pytest.fixture
def generated(db_session: Session, seeded: Seeded) -> Any:
    """Version 1: a real generated suite, with the run that links it to a flow."""
    return generate_suite(db_session, seeded)


def review() -> TestSuiteReviewService:
    return TestSuiteReviewService()


def versions_for(db_session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        db_session.execute(
            sa.select(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
            .order_by(SuiteVersionRow.version_no)
        ).scalars()
    )


def edit(
    db_session: Session,
    seeded: Seeded,
    payload: dict[str, Any],
    *,
    base_version_no: int = 1,
    created_by: str | None = None,
) -> Any:
    return review().submit_edit(
        db_session,
        project_id=seeded.project_id,
        request=TestSuiteEditRequest(
            test_suite=TestSuite.model_validate(payload),
            base_version_no=base_version_no,
            created_by=created_by,
        ),
    )


# --- a successful edit, and its lineage -------------------------------------------


def test_an_edit_becomes_the_next_version(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["title"] = "login rejects an email the reviewer rewrote"

    detail = edit(db_session, seeded, payload)

    assert detail.version_no == 2
    assert detail.origin.value == "human_edited"
    assert detail.is_current is True
    assert detail.test_suite.qa[0].title == "login rejects an email the reviewer rewrote"


def test_the_edit_chains_its_parent_and_demotes_it(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Append-only: the parent row stays, and only `is_current` moves."""
    parent_id = generated.test_suite_version.id

    detail = edit(db_session, seeded, valid_suite_payload(seeded))

    assert detail.parent_version_id == parent_id
    rows = versions_for(db_session, seeded.project_id)
    assert [row.version_no for row in rows] == [1, 2]
    assert [row.is_current for row in rows] == [False, True]
    assert rows[0].origin is ArtifactOrigin.AI_GENERATED, "the generated row is intact"


def test_the_generated_artifact_is_not_rewritten_by_an_edit(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Version 1 remains readable, and remains what the model produced."""
    import json

    before = json.dumps(versions_for(db_session, seeded.project_id)[0].artifact, sort_keys=True)

    payload = valid_suite_payload(seeded)
    payload["qa"] = payload["qa"][:5]  # the reviewer deletes a screen's worth
    edit(db_session, seeded, payload)

    rows = versions_for(db_session, seeded.project_id)
    assert json.dumps(rows[0].artifact, sort_keys=True) == before
    assert len(TestSuite.model_validate(rows[1].artifact).qa) == 5


def test_an_edit_may_be_edited_again(db_session: Session, seeded: Seeded, generated: Any) -> None:
    """The chain keeps going, and each edit bases on the one before it."""
    first = edit(db_session, seeded, valid_suite_payload(seeded))
    second = edit(db_session, seeded, valid_suite_payload(seeded), base_version_no=2)

    assert (first.version_no, second.version_no) == (2, 3)
    assert second.parent_version_id == first.id


def test_the_actor_is_recorded_and_defaults_to_a_human(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    named = edit(db_session, seeded, valid_suite_payload(seeded), created_by="human:asha")
    assert named.created_by == "human:asha"

    anonymous = edit(db_session, seeded, valid_suite_payload(seeded), base_version_no=2)
    assert anonymous.created_by == DEFAULT_ACTOR == "human"


# --- optimistic concurrency -------------------------------------------------------


def test_a_stale_base_version_is_refused(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Two reviewers, one of whom saved first: the second edit is refused.

    Version 1 is no longer current once the first edit lands, so an edit still
    claiming to be based on it would overwrite work it never saw.
    """
    edit(db_session, seeded, valid_suite_payload(seeded))

    with pytest.raises(VersionConflictError) as exc:
        edit(db_session, seeded, valid_suite_payload(seeded), base_version_no=1)

    details = exc.value.details
    assert details["base_version_no"] == 1
    assert details["current_version_no"] == 2
    assert len(versions_for(db_session, seeded.project_id)) == 2, "nothing was written"


def test_an_unknown_base_version_is_not_found(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    with pytest.raises(NotFoundError):
        edit(db_session, seeded, valid_suite_payload(seeded), base_version_no=99)


def test_another_projects_version_number_cannot_be_edited(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Project-scoped: version 1 of another project is simply not found here.

    The lookup is by (project, version_no), so a reviewer cannot reach across
    the boundary by number — the edit would otherwise be written into the wrong
    project's lineage.
    """
    other = seed_approved(db_session)
    generate_suite(db_session, other)

    assert versions_for(db_session, other.project_id)[0].version_no == 1

    empty_project = seed_approved(db_session)
    with pytest.raises(NotFoundError):
        edit(db_session, empty_project, valid_suite_payload(empty_project))

    assert versions_for(db_session, empty_project.project_id) == []


# --- no model is involved ---------------------------------------------------------


def test_editing_calls_no_provider(
    db_session: Session, seeded: Seeded, generated: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observed, not assumed: the provider factory must never be reached.

    `app.llm.factory.get_provider` is the only way a service obtains a
    provider, so making it explode proves the review path cannot call a model
    even by accident.
    """
    from app.llm import factory

    def explode(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("human review must never construct an LLM provider")

    monkeypatch.setattr(factory, "get_provider", explode)

    detail = edit(db_session, seeded, valid_suite_payload(seeded))
    assert detail.version_no == 2


def test_the_review_modules_import_no_provider_prompt_or_sdk() -> None:
    """Structural, so it cannot rot: review is rules, and rules only."""
    from pathlib import Path

    import app.testgen.review as rules
    import app.testgen.review_service as service

    for module in (rules, service):
        source = Path(module.__file__).read_text(encoding="utf-8")
        body = source.split('"""', 2)[2]  # past the module docstring
        for forbidden in (
            "generate_structured",
            "build_test_suite_prompt",
            "google",
            "anthropic",
            "openai",
            "RunBudget",
        ):
            assert forbidden not in body, f"{module.__name__} must not touch {forbidden}"


def test_an_edit_records_no_processing_run_or_llm_call(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """A review is not a run: it costs nothing and is not audited as spend."""
    from app.models import LLMCall, ProcessingRun

    def counts() -> tuple[int, int]:
        runs = len(
            list(
                db_session.execute(
                    sa.select(ProcessingRun).where(ProcessingRun.project_id == seeded.project_id)
                ).scalars()
            )
        )
        calls = len(
            list(
                db_session.execute(
                    sa.select(LLMCall).where(LLMCall.project_id == seeded.project_id)
                ).scalars()
            )
        )
        return runs, calls

    before = counts()
    edit(db_session, seeded, valid_suite_payload(seeded))
    assert counts() == before


# --- the pinned flow -------------------------------------------------------------


def test_the_edit_is_validated_against_the_pinned_flow_not_the_current_one(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The retargeting trap, closed.

    A newer flow is approved whose screens are named differently. An edit of
    the *existing* suite is still judged against the flow the suite was
    generated from, so its cases stay valid — and a case naming the new flow's
    screen is refused, because this suite was never written for that flow.
    """
    from app.models.enums import ArtifactOrigin as Origin
    from app.schemas.flow import Flow
    from tests.testgen_fixtures import approve_flow, superseding_flow_data

    newer = Flow.model_validate(superseding_flow_data(seeded.seg))
    approve_flow(db_session, seeded.project_id, newer, origin=Origin.AI_GENERATED)

    # The suite's own pin has not moved.
    pin = pinned_flow(
        db_session,
        project_id=seeded.project_id,
        version=versions_for(db_session, seeded.project_id)[0],
    )
    assert pin.version_no == 1
    assert sorted(s.screen_id for s in pin.flow.screens) == ["dashboard", "login"]

    # An edit using the original screens is accepted.
    assert edit(db_session, seeded, valid_suite_payload(seeded)).version_no == 2

    # One using the *new* flow's renamed screen is not.
    retargeted = valid_suite_payload(seeded)
    retargeted["qa"][0]["screen_id"] = "signin"
    with pytest.raises(TestSuiteValidationError) as exc:
        edit(db_session, seeded, retargeted, base_version_no=2)

    assert exc.value.details["unknown_screen_ids"] == ["signin"]
    assert exc.value.details["declared_screen_ids"] == ["dashboard", "login"]


def test_an_unknown_screen_id_is_refused_with_the_declared_set(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    payload = valid_suite_payload(seeded)
    payload["qa"][2]["screen_id"] = "checkout"

    with pytest.raises(TestSuiteValidationError) as exc:
        edit(db_session, seeded, payload)

    assert exc.value.details["unknown_screen_ids"] == ["checkout"]
    assert any("checkout" in problem for problem in exc.value.problems)
    assert len(versions_for(db_session, seeded.project_id)) == 1, "nothing was written"


def test_a_suite_with_no_generation_run_cannot_be_edited(
    db_session: Session, seeded: Seeded
) -> None:
    """A lineage with no flow link is refused, never silently retargeted.

    Hand-inserting a version — which only a test or a migration would do —
    leaves no `ProcessingRun`, so there is nothing saying which flow its cases
    were written for. Validating it against the currently approved flow would
    be a guess, so the edit is refused instead.
    """
    from app.testgen.versioning import append_version

    append_version(
        db_session,
        project_id=seeded.project_id,
        suite=TestSuite.model_validate(valid_suite_payload(seeded)),
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:orphan",
    )
    db_session.flush()

    with pytest.raises(NotFoundError, match="not linked to a flow version"):
        edit(db_session, seeded, valid_suite_payload(seeded))


# --- traceability, and the dropped-ref rule ---------------------------------------


def test_a_citation_that_points_nowhere_is_refused(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Illegal for a human too: a broken citation is broken data."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [explicit("seg_notreal_0001")]

    with pytest.raises(TraceabilityError):
        edit(db_session, seeded, payload)

    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_a_surviving_case_may_not_drop_the_refs_it_had(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The contract's non-regression rule, which needs the parent to see.

    Emptying `source_refs` on a case that still exists is indistinguishable
    from a case a human wrote from scratch unless the parent is consulted — so
    it is, and the lost segment is named.
    """
    payload = valid_suite_payload(seeded)
    lost = payload["qa"][0]["source_refs"][0]["segment_id"]
    payload["qa"][0]["source_refs"] = []

    with pytest.raises(TraceabilityError) as exc:
        edit(db_session, seeded, payload)

    problems = exc.value.details["problems"]
    assert any(
        problem["kind"] == "dropped_refs" and problem["segment_id"] == lost for problem in problems
    )
    assert any(problem["path"] == "qa[0]" for problem in problems)


def test_deleting_a_case_outright_is_allowed(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Its refs leave with it: a reviewer may remove a bad case."""
    payload = valid_suite_payload(seeded)
    removed = payload["qa"].pop(3)

    detail = edit(db_session, seeded, payload)

    assert detail.qa_count == EXPECTED_QA_COUNT - 1
    assert all(case.test_id != removed["test_id"] for case in detail.test_suite.qa)


def test_an_added_case_may_cite_nothing(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """A human may add a test the source does not state — the M4 exemption."""
    payload = valid_suite_payload(seeded)
    payload["qa"].append(
        {
            "test_id": "QA-HUMAN-001",
            "title": "login survives a browser back navigation",
            "category": "edge",
            "screen_id": "login",
            "preconditions": [],
            "steps": [{"action": "Sign in"}, {"action": "Press the browser back button"}],
            "expected_result": "The dashboard is still shown",
            "priority": "low",
            "source_refs": [],
        }
    )

    detail = edit(db_session, seeded, payload)

    assert detail.qa_count == EXPECTED_QA_COUNT + 1
    added = next(c for c in detail.test_suite.qa if c.test_id == "QA-HUMAN-001")
    assert added.source_refs == []


def test_adding_refs_and_inferences_is_allowed(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [
        *payload["qa"][0]["source_refs"],
        inferred(seeded.seg(2), "the reviewer concluded this from the same rule"),
    ]

    detail = edit(db_session, seeded, payload)
    assert len(detail.test_suite.qa[0].source_refs) == 2


def test_the_inference_marker_rules_are_the_existing_ones(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Unchanged from M1/M4, in both directions — stated rather than assumed.

    A reason on an *explicit* ref is a contradiction, so the schema refuses it
    whoever submits it. A reason *missing* from an inferred ref is the M4
    human-edit exemption: `missing_inference_reason` is AI-only, because a
    reviewer marking a case as inferred without writing an essay is a
    legitimate draft state. An AI-generated suite is still held to the full
    rule — `tests/test_testgen_traceability.py` pins that side.
    """
    from pydantic import ValidationError

    contradictory = valid_suite_payload(seeded)
    contradictory["qa"][0]["source_refs"] = [
        {
            "segment_id": seeded.seg(1),
            "confidence": "explicit",
            "inference_reason": "but it is explicit",
        }
    ]
    with pytest.raises(ValidationError):
        TestSuite.model_validate(contradictory)

    bare_inference = valid_suite_payload(seeded)
    bare_inference["qa"][0]["source_refs"] = [
        {"segment_id": seeded.seg(1), "confidence": "inferred", "inference_reason": None}
    ]
    assert edit(db_session, seeded, bare_inference).version_no == 2


# --- the editing contract: a draft, not an assertion ------------------------------


def test_an_edit_below_the_per_screen_minimum_is_allowed(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """The decision this module exists to pin.

    The per-screen minimum bounds what one *generation* must produce. A
    reviewer deleting four of a screen's five cases is not generating anything,
    and refusing the save would make the reviewer's job impossible — so the
    edit lands, and the minimum is re-asserted at approval instead.
    """
    payload = valid_suite_payload(seeded, per_screen=1)
    assert len(payload["qa"]) == 2

    detail = edit(db_session, seeded, payload)

    assert detail.version_no == 2
    assert detail.qa_count == 2


def test_an_edit_that_fails_the_quality_gate_is_allowed(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """Work in progress is savable. Approval is where quality binds.

    The same artifact is refused by `POST /tests/approvals` — see
    `tests/test_testgen_approval.py::test_approving_an_unexecutable_suite_is_refused`.
    """
    from app.testgen.quality import check_quality

    payload = valid_suite_payload(seeded)
    payload["qa"][0]["expected_result"] = "The system handles this correctly."
    assert check_quality(TestSuite.model_validate(payload)), "the gate does object"

    assert edit(db_session, seeded, payload).version_no == 2


def test_a_qa_only_edit_is_allowed(db_session: Session, seeded: Seeded, generated: Any) -> None:
    """The permissive stored contract, deliberately preserved.

    M1 pins that `TestSuite` accepts a one-sided suite, because a reviewer may
    legitimately be mid-edit. Generation refuses it at the schema boundary and
    approval refuses it too — editing is the one place it is allowed.
    """
    payload = valid_suite_payload(seeded)
    payload["developer"] = []

    detail = edit(db_session, seeded, payload)

    assert detail.developer_count == 0
    assert detail.qa_count == EXPECTED_QA_COUNT


def test_an_empty_suite_is_rejected_by_the_stored_contract(seeded: Seeded) -> None:
    """Permissive is not unbounded: *something* must be submitted."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TestSuite.model_validate({"qa": [], "developer": []})


def test_nothing_is_trimmed_or_rewritten(
    db_session: Session, seeded: Seeded, generated: Any
) -> None:
    """What the reviewer submitted is what is stored, byte for byte.

    Including the padded `test_data` M5.2 widened the schema to preserve: an
    edit that normalized it would quietly destroy the case's whole point.
    """
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["steps"] = [
        {
            "action": "Enter the email with surrounding spaces and uppercase",
            "test_data": "  Test@Example.com  ",
        },
        {"action": "Submit"},
    ]

    detail = edit(db_session, seeded, payload)

    stored = TestSuite.model_validate(versions_for(db_session, seeded.project_id)[1].artifact)
    assert stored == TestSuite.model_validate(payload)
    assert detail.test_suite.qa[0].steps[0].test_data == "  Test@Example.com  "
