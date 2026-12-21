"""The zero-actions failure, and the one repair that recovers it.

**The run this module exists for.** A 31-segment PDF describing a student portal
- sign in, move to a dashboard, submit a request, cancel it, sign out - came back
from `gemini-3-flash-preview` with **3 screens, elements present, and 0 actions**.
`DocumentFlowDraft` refuses that, correctly: a document that describes a user
journey describes at least one thing a user does. The provider turned the
refusal into a repairable `LLMError` carrying the rejected JSON, and the run then
ended anyway - because `FLOW_REPAIR_ATTEMPTS` is 0, so the bounded repair loop
had no attempt to spend.

Two defects, one symptom:

1. **The prompt understated the rule it was judged by.** Version 2 said "a
   reconstruction in which no screen has any element or any action is not an
   answer", which a draft with elements and no actions literally satisfies. The
   contract requires *both*, separately. Version 3 says so.
2. **A recoverable failure was fatal.** The repair prompt for this stage already
   hands the model its own rejected answer and tells it that a listed problem is
   something *missing*. It had simply never been allowed to run.

The response stopped with `STOP`, not `MAX_TOKENS`, so nothing here raises an
output ceiling: there is no evidence of truncation and raising a limit would only
make the same answer more expensive.

Offline: `FakeProvider` throughout. No key, no network, no paid call.
"""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.core.errors import LLMError
from app.flow.document import (
    DOCUMENT_STAGE1_PROMPT_VERSION,
    MINIMUM_ACTIONS,
    MINIMUM_ELEMENTS,
    DocumentFlowDraft,
    build_document_screens_prompt,
)
from app.flow.failures import (
    FAILURE_REASON,
    RETRIES_EXHAUSTED,
    VALIDATION_FAILED,
)
from app.flow.prompt import FlowPromptContext
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    DOCUMENT_STAGE1_REPAIR_PURPOSE,
    DOCUMENT_STAGE2_PURPOSE,
    STAGE1_PURPOSE,
    TRANSCRIPT_EXTRACT_PURPOSE,
    FlowReconstructionService,
)
from app.models.processing import ProcessingRun
from tests.fakes import FakeProvider
from tests.test_flow_document_batching import doc_segments
from tests.test_flow_long_walkthrough import purge_project

#: The shape the mini spec has: 31 segments, below the batching bound, so one
#: screens call and one navigation call.
SEGMENT_COUNT = 31


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


def ref(segment_id: str) -> dict[str, str]:
    return {"segment_id": segment_id, "confidence": "explicit"}


def screen(screen_id: str, segment_id: str, *, with_actions: bool) -> dict[str, Any]:
    """One screen with controls, and with or without the steps a user takes.

    The `with_actions=False` shape is the real failure: controls were described,
    so the element floor is cleared, and nothing a user *does* was.
    """
    cite = [ref(segment_id)]
    return {
        "screen_id": screen_id,
        "name": screen_id.replace("-", " ").title(),
        "elements": [
            {
                "element_id": f"{screen_id}-field",
                "label": "Identifier",
                "element_type": "text_input",
                "source_refs": cite,
            }
        ],
        "actions": (
            [
                {
                    "action_id": f"{screen_id}-submit",
                    "description": "The user submits the form",
                    "element_id": f"{screen_id}-field",
                    "source_refs": cite,
                }
            ]
            if with_actions
            else []
        ),
        "rules": [],
        "source_refs": cite,
    }


def draft_payload(segment_id: str, *, with_actions: bool) -> dict[str, Any]:
    """Three screens, as the failing run returned."""
    return {
        "name": "Student portal",
        "entry_screen_id": "sign-in",
        "screens": [
            screen(name, segment_id, with_actions=with_actions)
            for name in ("sign-in", "dashboard", "apply-for-leave")
        ],
        "rules": [],
        "source_refs": [ref(segment_id)],
    }


# --- 1. the contract still refuses the shape ------------------------------------


def test_three_screens_with_controls_and_no_actions_is_refused() -> None:
    """The failing answer, against the contract, with the reason it gives.

    Pinned as a payload rather than as a description, because "0 actions across
    3 screens" is the exact shape a passing test must keep refusing.
    """
    from pydantic import ValidationError

    payload = draft_payload("seg_aaaaaa_0001", with_actions=False)

    with pytest.raises(ValidationError) as exc:
        DocumentFlowDraft.model_validate(payload)

    message = str(exc.value)
    assert "declares 0 action(s) across 3 screen(s)" in message
    assert "Declare the steps the source states" in message
    # The element floor was cleared: this is specifically the actions failure.
    assert "element(s)" not in message


def test_the_same_draft_with_one_action_is_accepted() -> None:
    """The floor is one action in the whole draft, not one per screen.

    A document may mention a screen without saying anything happens there, and
    demanding an action per screen would be asking for an invented step.
    """
    payload = draft_payload("seg_aaaaaa_0001", with_actions=False)
    payload["screens"][0]["actions"] = [
        {
            "action_id": "sign-in-submit",
            "description": "The student signs in",
            "source_refs": [ref("seg_aaaaaa_0001")],
        }
    ]

    assert DocumentFlowDraft.model_validate(payload) is not None
    assert (MINIMUM_ELEMENTS, MINIMUM_ACTIONS) == (1, 1)


# --- 2. the prompt now states the rule it is judged by --------------------------


def test_the_prompt_states_both_floors_as_separate_requirements() -> None:
    """Defect 1: version 2's wording was satisfiable by elements alone.

    "no screen has any element or any action is not an answer" reads as one
    disjunctive condition, and a draft with controls and no steps meets it. The
    contract checks the two separately, so the prompt has to say so.
    """
    task = build_document_screens_prompt(
        FlowPromptContext(project_name="Doc"), doc_segments(SEGMENT_COUNT)
    ).user.split("\n\nTASK\n\n")[1]

    assert "BOTH CHECKED SEPARATELY" in task
    assert "at least one ELEMENT somewhere in the draft" in task
    assert "at least one ACTION somewhere in the draft" in task
    assert "Declaring controls and no actions does not satisfy the second" in task
    # And it says what an action is, in terms any document's journey uses.
    assert "things a user *does*" in task
    assert "citing the segment that states it" in task


def test_the_prompt_still_refuses_to_invite_invention() -> None:
    """The other half of the floor, which must not be lost to the first.

    Demanding actions everywhere would buy invented steps for screens the
    document only mentions - which is worse than the failure being fixed.
    """
    task = build_document_screens_prompt(
        FlowPromptContext(project_name="Doc"), doc_segments(SEGMENT_COUNT)
    ).user.split("\n\nTASK\n\n")[1]

    assert "may legitimately have no elements and no actions" in task
    assert "do not invent one to fill it" in task
    assert "nothing the document does not state belongs in the result" in task


def test_the_prompt_version_moved_with_the_text() -> None:
    """So a checkpoint written under the old wording is not reused as this one.

    5 since `source_refs` became required on every claim the gate blocks on
    (`app.flow.references`): a v4 checkpoint may legitimately hold a claim with
    no references, which is the shape v5 forbids, so reuse must not cross it.
    """
    assert DOCUMENT_STAGE1_PROMPT_VERSION == 5


# --- 3. the repair that recovers it ---------------------------------------------


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def seeded(factory: sessionmaker[Session]) -> Iterator[tuple[uuid.UUID, list[Any]]]:
    """A committed 31-segment PDF project: the failing run's own shape."""
    from app.models import Project, Website
    from app.models.document import Document
    from app.models.document import SourceSegment as SourceSegmentRow

    segments = doc_segments(SEGMENT_COUNT, document_id=uuid.uuid4())
    with factory() as session:
        website = Website(name=f"portal {uuid.uuid4().hex[:8]}", base_url="https://portal.test")
        project = Project(website=website, name="student portal spec")
        session.add(project)
        session.flush()
        document = Document(
            project_id=project.id,
            filename="spec.pdf",
            source_type="pdf",
            storage_path="inline://test/spec.pdf",
            metadata_={},
        )
        session.add(document)
        session.flush()
        for segment in segments:
            session.add(
                SourceSegmentRow(
                    document_id=document.id,
                    segment_id=segment.segment_id,
                    text=segment.text,
                    source_type="pdf",
                    ordinal=segment.ordinal,
                    metadata_={},
                )
            )
        session.commit()
        project_id = project.id

    yield project_id, segments

    purge_project(factory, project_id)


def answers(segments: list[Any], *, first_has_actions: bool) -> list[Any]:
    """A screens answer, then the navigation answer the stage after it needs."""
    first = segments[0].segment_id
    return [
        draft_payload(first, with_actions=first_has_actions),
        {"navigation": []},
    ]


def test_a_draft_with_no_actions_is_repaired_once_and_the_run_succeeds(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """The whole point: a recoverable failure is now recovered.

    Call 1 returns the failing shape. The stage re-asks once, with the problem
    and the rejected draft, and the second answer is accepted - so a flow is
    persisted instead of a 502.
    """
    project_id, segments = seeded
    first = segments[0].segment_id
    script = [
        draft_payload(first, with_actions=False),  # the real failure
        draft_payload(first, with_actions=True),  # what the repair asks for
        {"navigation": []},
    ]

    with factory() as session:
        service = FlowReconstructionService(provider=FakeProvider(*script), settings=settings_for())
        response = service.reconstruct(session, project_id=project_id)
        calls = list(service.provider.calls)  # type: ignore[attr-defined]

    assert [call.purpose for call in calls] == [
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE1_REPAIR_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
    ]
    assert response.flow_version.screen_count == 3
    assert response.traceability.ok is True


def test_the_repair_is_told_what_was_missing_and_shown_its_own_answer(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """A repair that cannot see the rejected draft cannot "keep what was right".

    The rejection happens *inside* the provider, before any model object exists,
    so the only record of what was written is `LLMError.raw_output`. If that
    stopped reaching the repair prompt, the re-ask would be a blind retry at
    full price.
    """
    project_id, segments = seeded
    first = segments[0].segment_id

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(
                draft_payload(first, with_actions=False),
                draft_payload(first, with_actions=True),
                {"navigation": []},
            ),
            settings=settings_for(),
        )
        service.reconstruct(session, project_id=project_id)
        repair = service.provider.calls[1].prompt  # type: ignore[attr-defined]

    assert "0 action(s) across 3 screen(s)" in repair, "the specific problem"
    assert "Declare the steps the source states" in repair
    assert '"screen_id": "apply-for-leave"' in repair, "its own rejected draft"
    assert "something MISSING" in repair, "and what correcting it means"
    assert first in repair, "the catalogue is still citable"


def test_a_second_failure_ends_the_run_rather_than_looping(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """One repair means exactly two calls. No loop, at any provider behaviour.

    The bound is a `range`, so a model that returns the same unusable shape
    twice costs two calls and stops - which is the property that makes allowing
    a repair safe at all.
    """
    project_id, segments = seeded
    first = segments[0].segment_id
    failing = draft_payload(first, with_actions=False)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(failing, failing, failing, failing),
            settings=settings_for(),
        )
        with pytest.raises(LLMError) as exc:
            service.reconstruct(session, project_id=project_id)
        calls = list(service.provider.calls)  # type: ignore[attr-defined]

    assert len(calls) == 2, "the first attempt and one repair, never more"
    assert [call.purpose for call in calls] == [
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE1_REPAIR_PURPOSE,
    ]
    # `retries_exhausted`, not `validation_failed`: the repair was spent and the
    # answer was still unusable, which is a different thing to act on - the
    # remedy is the prompt or the source, not another attempt.
    assert exc.value.details[FAILURE_REASON] == RETRIES_EXHAUSTED
    assert exc.value.details["repair_attempted"] is True
    assert exc.value.details["repair_attempts_allowed"] == 1
    assert exc.value.details["billed"] is True, "both attempts generated output"
    assert "0 action(s)" in str(exc.value.details.get("output_problems"))


def test_a_first_attempt_failure_is_not_yet_exhausted(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """The distinction the two kinds carry, from the same underlying rejection.

    A first rejection with a repair still available is `validation_failed` and
    is about to be re-asked; the same rejection after the repair is
    `retries_exhausted` and is not. Reporting both as one would make a run that
    recovered indistinguishable from a run that gave up.
    """
    from app.flow.failures import classify_failure

    project_id, segments = seeded
    failing = draft_payload(segments[0].segment_id, with_actions=False)
    captured: list[Any] = []

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(failing, failing), settings=settings_for()
        )
        try:
            service.reconstruct(session, project_id=project_id)
        except LLMError as exc:
            captured.append(exc)

    assert captured, "the run failed after its repair"
    # The same exception object, classified as a first attempt would have been.
    assert classify_failure(captured[0], retries_exhausted=False) == VALIDATION_FAILED
    assert classify_failure(captured[0], retries_exhausted=True) == RETRIES_EXHAUSTED


def test_no_flow_is_persisted_when_both_attempts_fail(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """An invalid flow is never accepted, repair or no repair.

    The fix is a second chance at a valid answer, not a lowered bar.
    """
    from app.flow.versioning import current_version

    project_id, segments = seeded
    failing = draft_payload(segments[0].segment_id, with_actions=False)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(failing, failing), settings=settings_for()
        )
        with pytest.raises(LLMError):
            service.reconstruct(session, project_id=project_id)

    with factory() as session:
        assert current_version(session, project_id) is None


def test_the_run_records_that_it_spent_a_repair(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """Two paid calls for one stage has to be visible, not silent.

    A repair is a full-price generation. A run that made one and did not say so
    would understate what it cost by half.
    """
    project_id, segments = seeded
    first = segments[0].segment_id

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(
                draft_payload(first, with_actions=False),
                draft_payload(first, with_actions=True),
                {"navigation": []},
            ),
            settings=settings_for(),
        )
        response = service.reconstruct(session, project_id=project_id)
        run = session.get(ProcessingRun, response.processing_run_id)
        assert run is not None
        summary = run.input_summary or {}

    assert summary["provider_calls"] == 3, "two for screens, one for navigation"


# --- 4. the blast radius of allowing a repair -----------------------------------


def test_only_the_document_stages_gained_a_repair() -> None:
    """Every other stage still fails fast, at the global zero.

    A transcript extraction that fails is usually failing for a reason another
    identical ask will not fix, and each re-ask is a full-price call - so the
    global setting is right where it is and stays there.
    """
    service = FlowReconstructionService(
        provider=FakeProvider(), settings=settings_for(flow_repair_attempts=0)
    )

    assert service._repairs_allowed(DOCUMENT_STAGE1_PURPOSE) == 1
    assert service._repairs_allowed(DOCUMENT_STAGE2_PURPOSE) == 1
    assert service._repairs_allowed(STAGE1_PURPOSE) == 0
    assert service._repairs_allowed(TRANSCRIPT_EXTRACT_PURPOSE) == 0


def test_the_document_repair_can_be_turned_off_again() -> None:
    """The previous fail-fast behaviour is one setting away."""
    service = FlowReconstructionService(
        provider=FakeProvider(), settings=settings_for(flow_document_repair_attempts=0)
    )

    assert service._repairs_allowed(DOCUMENT_STAGE1_PURPOSE) == 0


def test_no_output_ceiling_was_raised_to_fix_this() -> None:
    """The response stopped with STOP, not MAX_TOKENS.

    There is no evidence of truncation, so raising a ceiling would buy the same
    answer at a higher reservation. Pinned because "give it more room" is the
    tempting wrong fix for a schema failure.
    """
    settings = settings_for()

    assert settings.flow_document_screens_max_output_tokens == 16_000
    assert settings.flow_document_navigation_max_output_tokens == 16_000
    assert settings.llm_max_output_tokens == 16_000


# --- 5. the other half of the requirement: actions must be cited ----------------


def test_an_action_with_no_source_segment_is_refused_and_repaired_once(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """Declaring actions is half the requirement; citing them is the other half.

    An uncited action would be the easy way to satisfy a prompt that demands
    actions - and it is exactly what must not be accepted, because an action
    nothing in the source states is an invention.

    **The refusal moved one layer earlier, and the property did not change.**
    `validate_traceability` used to catch this after the draft was assembled,
    reporting "action carries no source_refs". Since `app.flow.references` gave
    the generation contract `min_length=1`, an empty list is refused when the
    response is *parsed* - so the diagnosis is now a field path,
    `screens.N.actions.0.source_refs`, naming every affected claim rather than
    the owning item. It still reaches the loop as a repairable failure, still
    buys exactly one targeted re-ask, and the traceability gate is unchanged and
    still has the final word. The gate remains reachable for human-edited
    artifacts and for references that are present but unknown.
    """
    project_id, segments = seeded
    first = segments[0].segment_id
    uncited = draft_payload(first, with_actions=True)
    for s in uncited["screens"]:
        for action in s["actions"]:
            action["source_refs"] = []

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(
                uncited,
                draft_payload(first, with_actions=True),
                {"navigation": []},
            ),
            settings=settings_for(),
        )
        response = service.reconstruct(session, project_id=project_id)
        calls = list(service.provider.calls)  # type: ignore[attr-defined]
        repair = calls[1].prompt

    assert [call.purpose for call in calls] == [
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE1_REPAIR_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
    ]
    assert "actions.0.source_refs" in repair, "the exact field path"
    assert "at least 1 item" in repair, "and why it was refused"
    # Every affected claim, not just the first: all three screens carried one.
    assert repair.count(".actions.0.source_refs") == 3
    assert response.traceability.ok is True


def test_an_uncited_action_is_never_accepted_even_after_the_repair(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """The bar is not lowered by giving the model a second chance at it.

    `LLMError` rather than `TraceabilityError` since the generation contract
    requires a non-empty `source_refs`: the same answer is now refused when it
    is parsed instead of after it is assembled. What this test guards is
    unchanged - two calls, one repair, nothing persisted.
    """
    from app.flow.versioning import current_version

    project_id, segments = seeded
    uncited = draft_payload(segments[0].segment_id, with_actions=True)
    for s in uncited["screens"]:
        for action in s["actions"]:
            action["source_refs"] = []

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(uncited, uncited), settings=settings_for()
        )
        with pytest.raises(LLMError):
            service.reconstruct(session, project_id=project_id)
        assert len(service.provider.calls) == 2  # type: ignore[attr-defined]

    with factory() as session:
        assert current_version(session, project_id) is None
