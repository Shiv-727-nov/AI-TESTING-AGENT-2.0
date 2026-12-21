"""The document path: what it refuses, what it preserves, and who takes it.

The two defects a 32-segment PDF exposed, and the routing that keeps the fix
away from recorded walkthroughs:

* **A - dangling navigation.** One single-pass call had to mint an `action_id`
  namespace and reference it in the same answer. The document path asks for
  navigation second, against `build_scoped_navigation_model`, so an undeclared
  action is not a value the schema admits - and a *declared* one still is,
  because nulling every reference was never the fix.
* **B - thin flows.** Three screens, no elements, no actions. The failing run
  and the one PDF run that previously "succeeded" produced the same skeleton;
  the second validated only because it happened to null every `action_id`.
  `DocumentFlowDraft` refuses that answer.

The captured response in `tests/fixtures/pdf_single_pass_rejection/` is the
real one, and `tests/test_flow_pdf_single_pass_diagnosis.py` pins what it did
before. This module pins what the new path does with the same material.

Offline: no provider, no browser, no network. The fake answers from a script.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMError
from app.flow.completeness import SourceEvidence
from app.flow.document import (
    DOCUMENT_STAGE1_PROMPT_VERSION,
    MINIMUM_ACTIONS,
    MINIMUM_ELEMENTS,
    DocumentFlowDraft,
    build_document_screens_prompt,
    thin_screens,
)
from app.flow.prompt import (
    PROMPT_VERSION,
    STAGE1_PROMPT_VERSION,
    STAGE1B_PROMPT_VERSION,
    STAGE2_PROMPT_VERSION,
    FlowPromptContext,
)
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    DOCUMENT_STAGE1_REPAIR_PURPOSE,
    DOCUMENT_STAGE2_PURPOSE,
    PURPOSE,
    STAGE1_PURPOSE,
    STAGE2_PURPOSE,
    FlowReconstructionService,
)
from app.flow.staged import FlowDraft, build_scoped_navigation_model
from app.models import FlowVersion
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from tests.fakes import FakeProvider
from tests.test_flow_staged import (
    calls_of,
    canonical_navigation,
    draft_data,
    seed_document,
    seed_walkthrough,
)

PDF_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "pdf_single_pass_rejection"


def pdf_segments() -> list[SourceSegment]:
    """The 32 segments of the PDF that failed, exported read-only."""
    return [
        SourceSegment.model_validate(row)
        for row in json.loads((PDF_FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]


def captured_single_pass_answer() -> dict[str, Any]:
    """The answer the single-pass call actually returned for that PDF."""
    return json.loads((PDF_FIXTURES / "rejected_flow_response.json").read_text(encoding="utf-8"))


def ref(segment_id: str = "seg_a1b2c3_0001") -> dict[str, str]:
    return {"segment_id": segment_id, "confidence": "explicit"}


def document_draft(**overrides: Any) -> dict[str, Any]:
    """A minimal draft that clears the floor: one element, one action."""
    payload: dict[str, Any] = {
        "schema_version": 1,
        "name": "From a document",
        "source_refs": [ref()],
        "screens": [
            {
                "screen_id": "login",
                "name": "Login",
                "source_refs": [ref()],
                "elements": [
                    {
                        "element_id": "email",
                        "label": "Email",
                        "element_type": "text_input",
                        "source_refs": [ref()],
                    }
                ],
                "actions": [
                    {
                        "action_id": "submit-login",
                        "description": "The user submits the form",
                        "element_id": "email",
                        "source_refs": [ref()],
                    }
                ],
            },
            {
                "screen_id": "dashboard",
                "name": "Dashboard",
                "source_refs": [ref()],
                # **Explicitly empty, not absent.** A screen the document only
                # mentions in passing is still legitimate - and since
                # `DeclaredScreen` made both arrays required of the provider,
                # the way to say "nothing here" is `[]`. Omitting the keys is
                # what two real responses did instead of answering, which is
                # the failure that class exists to make impossible.
                "elements": [],
                "actions": [],
            },
        ],
    }
    payload.update(overrides)
    return payload


# --- 1. defect B: a skeleton is refused --------------------------------------


def test_the_captured_skeleton_is_refused_by_the_document_draft() -> None:
    """The real answer that produced the 502, against the current contract.

    Its three screens carry no elements and no actions - by *omitting* both
    keys, which is what every real failure of this shape has done. The
    single-pass contract accepted it and failed later on the dangling
    references; now it is refused twice over, and the structural refusal comes
    first: `DeclaredScreen` requires both keys, so the answer never reaches the
    floor. The message therefore names the missing keys per screen rather than
    counting what the whole draft declared - which is strictly more actionable,
    and `test_the_floor_still_refuses_an_explicitly_empty_draft` keeps the
    floor's own message under test.
    """
    captured = captured_single_pass_answer()
    without_navigation = {key: value for key, value in captured.items() if key != "navigation"}

    with pytest.raises(ValidationError) as exc:
        DocumentFlowDraft.model_validate(without_navigation)

    missing = {
        ".".join(str(part) for part in error["loc"])
        for error in exc.value.errors()
        if error["type"] == "missing"
    }
    assert missing == {
        f"screens.{index}.{field}" for index in range(3) for field in ("elements", "actions")
    }, "every screen is told which keys it owes"


def test_the_floor_still_refuses_an_explicitly_empty_draft() -> None:
    """The semantic half, which the structural requirement does not replace.

    A model that answers `[]` everywhere has satisfied the schema and described
    nothing, so the floor is what refuses it - and it is the message a repair
    round acts on. Keeping both is the point: one makes the decoder answer, the
    other judges the answer.
    """
    captured = captured_single_pass_answer()
    empty = {key: value for key, value in captured.items() if key != "navigation"}
    for screen in empty["screens"]:
        screen["elements"] = []
        screen["actions"] = []

    with pytest.raises(ValidationError) as exc:
        DocumentFlowDraft.model_validate(empty)

    message = str(exc.value)
    assert "declares 0 element(s) across 3 screen(s)" in message
    assert "declares 0 action(s) across 3 screen(s)" in message
    assert "Declare the controls the source names" in message


@pytest.mark.parametrize(
    ("elements", "actions", "accepted"),
    [
        (0, 0, False),
        (1, 0, False),
        (0, 1, False),
        (1, 1, True),
        (4, 3, True),
    ],
)
def test_the_floor_is_one_of_each_across_the_whole_draft(
    elements: int, actions: int, accepted: bool
) -> None:
    """Whole-draft, not per-screen, and that is deliberate.

    A document may mention a screen without describing anything on it, and
    demanding an element there would be asking for an invented control. What
    is refused is the answer that describes an application as a list of
    screen names.
    """
    assert (MINIMUM_ELEMENTS, MINIMUM_ACTIONS) == (1, 1)
    payload = document_draft()
    # Both keys are always present from here on; the parametrisation varies how
    # many entries they hold, including zero.
    payload["screens"][0]["actions"] = []
    payload["screens"][0]["elements"] = [
        {
            "element_id": f"e{index}",
            "label": f"Field {index}",
            "element_type": "text_input",
            "source_refs": [ref()],
        }
        for index in range(elements)
    ]
    payload["screens"][0]["actions"] = [
        {
            "action_id": f"a{index}",
            "description": f"The user does thing {index}",
            "source_refs": [ref()],
        }
        for index in range(actions)
    ]

    if accepted:
        assert DocumentFlowDraft.model_validate(payload) is not None
    else:
        with pytest.raises(ValidationError):
            DocumentFlowDraft.model_validate(payload)


def test_a_screen_with_nothing_on_it_is_reported_not_filled_in() -> None:
    """The honest half of the floor: thinness is surfaced, never invented away."""
    draft = DocumentFlowDraft.model_validate(document_draft())

    assert thin_screens(draft.screens) == ("dashboard",)
    assert thin_screens([]) == ()


def test_the_request_asks_for_elements_and_actions_per_screen() -> None:
    """Defect B at the other end: the prompt asks for what the floor requires."""
    prompt = build_document_screens_prompt(FlowPromptContext(project_name="Doc"), pdf_segments())

    assert prompt.prompt_version == DOCUMENT_STAGE1_PROMPT_VERSION
    task = prompt.user.split("\n\nTASK\n\n")[1]
    assert "every control the document names on it" in task
    assert "every step the document says a user performs there" in task
    assert "do not invent one to fill it" in task
    assert "will be rejected" in task
    assert "Do not produce navigation" in task
    # The catalogue is the shared one: every segment is still citable.
    assert prompt.segment_count == 32
    assert len(prompt.segment_ids) == 32


# --- 2. defect A: a dangling reference is unrepresentable --------------------


def test_the_captured_edges_cannot_be_expressed_against_the_declared_actions() -> None:
    """The real navigation that failed, against the second call's schema.

    `open-product-card` was never declared, so it is not a value `action_id`
    can take - the failure happens at parse time, with the undeclared name,
    instead of after assembly with a dangling reference.
    """
    captured = captured_single_pass_answer()
    screens = FlowDraft.model_validate(
        {
            "schema_version": 1,
            "name": "Screens as the first call declared them",
            "source_refs": [ref()],
            "screens": [
                {
                    "screen_id": screen["screen_id"],
                    "name": screen["name"],
                    "source_refs": [ref()],
                }
                for screen in captured["screens"]
            ],
        }
    ).screens
    scoped = build_scoped_navigation_model(screens)

    with pytest.raises(ValidationError):
        scoped.model_validate({"navigation": captured["navigation"]})


def test_a_declared_action_is_preserved_rather_than_nulled() -> None:
    """The shortcut not taken. A real reference survives the narrowing."""
    draft = FlowDraft.model_validate(document_draft())
    scoped = build_scoped_navigation_model(draft.screens)

    plan = scoped.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "login",
                    "to_screen_id": "dashboard",
                    "action_id": "submit-login",
                    "source_refs": [ref()],
                }
            ]
        }
    )

    assert plan.navigation[0].action_id == "submit-login"


def test_an_action_of_another_screen_is_refused_on_this_one() -> None:
    """Scoped per from-screen, so a real action in the wrong place is refused."""
    draft = FlowDraft.model_validate(document_draft())
    scoped = build_scoped_navigation_model(draft.screens)

    with pytest.raises(ValidationError):
        scoped.model_validate(
            {
                "navigation": [
                    {
                        "from_screen_id": "dashboard",
                        "to_screen_id": "login",
                        "action_id": "submit-login",
                        "source_refs": [ref()],
                    }
                ]
            }
        )


# --- 3. the path, end to end over the real PDF segments ----------------------


@pytest.fixture
def pdf_project(db_session: Session, project_id: uuid.UUID) -> uuid.UUID:
    """A project whose segments are the 32 the failing PDF produced."""
    from app.models import Document as DocumentRow
    from app.models import SourceSegment as SourceSegmentRow
    from app.models.enums import SourceType

    document = DocumentRow(
        id=uuid.uuid4(),
        project_id=project_id,
        filename="DemoBlaze_Ingestion_E2E_Sample.pdf",
        source_type=SourceType.PDF,
        storage_path="inline://test/sample.pdf",
        metadata_={},
    )
    db_session.add(document)
    db_session.flush()
    for segment in pdf_segments():
        db_session.add(
            SourceSegmentRow(
                document_id=document.id,
                segment_id=segment.segment_id,
                text=segment.text,
                source_type=SourceType.PDF,
                ordinal=segment.ordinal,
                page=segment.page,
                metadata_=segment.metadata,
            )
        )
    db_session.flush()
    return project_id


def pdf_answers() -> tuple[dict[str, Any], dict[str, Any]]:
    """A faithful two-call answer for the PDF, citing its real segments.

    Built from the fixture's own segment IDs, so every claim is traceable to
    something the document actually says - which is what the path requires
    and what makes this a test of the path rather than of a forgiving fake.
    """
    ids = [segment.segment_id for segment in pdf_segments()]

    def cite(index: int) -> dict[str, str]:
        return {"segment_id": ids[index % len(ids)], "confidence": "explicit"}

    draft = {
        "schema_version": 1,
        "name": "DemoBlaze storefront",
        "entry_screen_id": "home-catalogue",
        "source_refs": [cite(0)],
        "screens": [
            {
                "screen_id": "home-catalogue",
                "name": "Home catalogue",
                "source_refs": [cite(4)],
                "elements": [
                    {
                        "element_id": "product-card",
                        "label": "Product card",
                        "element_type": "link",
                        "source_refs": [cite(4)],
                    },
                    {
                        "element_id": "cart-nav",
                        "label": "Cart",
                        "element_type": "link",
                        "source_refs": [cite(11)],
                    },
                ],
                "actions": [
                    {
                        "action_id": "open-product-card",
                        "description": "The user opens a product details page from a card",
                        "element_id": "product-card",
                        "source_refs": [cite(4)],
                    }
                ],
            },
            {
                "screen_id": "product-details",
                "name": "Product details",
                "source_refs": [cite(11)],
                "elements": [
                    {
                        "element_id": "add-to-cart",
                        "label": "Add to cart",
                        "element_type": "button",
                        "source_refs": [cite(22)],
                    }
                ],
                "actions": [
                    {
                        "action_id": "add-product-to-cart",
                        "description": "The user activates Add to cart",
                        "element_id": "add-to-cart",
                        "source_refs": [cite(15)],
                    }
                ],
            },
            {
                "screen_id": "cart",
                "name": "Cart",
                "source_refs": [cite(12)],
                "elements": [
                    {
                        "element_id": "place-order",
                        "label": "Place Order",
                        "element_type": "button",
                        "source_refs": [cite(12)],
                    }
                ],
                "actions": [],
            },
        ],
    }
    navigation = {
        "navigation": [
            {
                "from_screen_id": "home-catalogue",
                "to_screen_id": "product-details",
                "action_id": "open-product-card",
                "source_refs": [cite(14)],
            },
            {
                "from_screen_id": "product-details",
                "to_screen_id": "cart",
                "action_id": None,
                "source_refs": [cite(16)],
            },
        ]
    }
    return draft, navigation


def test_the_pdf_reconstructs_through_two_calls_with_real_detail(
    db_session: Session, pdf_project: uuid.UUID
) -> None:
    """The failing project's segments, reconstructed and persisted.

    Not merely schema-valid: the stored flow carries elements and actions, and
    its one action-triggered edge names an action its own from-screen
    declares. A flow of three empty screens would fail the first call.
    """
    draft, navigation = pdf_answers()
    service = FlowReconstructionService(provider=FakeProvider(draft, navigation))

    response = service.reconstruct(db_session, project_id=pdf_project)

    assert [call.purpose for call in calls_of(service)] == [
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
    ]
    stored = Flow.model_validate(db_session.get(FlowVersion, response.flow_version.id).artifact)
    assert sum(len(screen.elements) for screen in stored.screens) == 4
    assert sum(len(screen.actions) for screen in stored.screens) == 2
    assert len(stored.navigation) == 2

    by_screen = {screen.screen_id: screen for screen in stored.screens}
    for edge in stored.navigation:
        if edge.action_id is None:
            continue
        assert edge.action_id in {
            action.action_id for action in by_screen[edge.from_screen_id].actions
        }
    assert response.traceability.ok is True


def test_every_claim_the_document_path_stores_cites_a_real_segment(
    db_session: Session, pdf_project: uuid.UUID
) -> None:
    """Traceability is the unchanged contract, enforced on this path too."""
    draft, navigation = pdf_answers()
    service = FlowReconstructionService(provider=FakeProvider(draft, navigation))

    response = service.reconstruct(db_session, project_id=pdf_project)

    stored = Flow.model_validate(db_session.get(FlowVersion, response.flow_version.id).artifact)
    allowed = {segment.segment_id for segment in pdf_segments()}
    cited = {reference.segment_id for reference in stored.iter_source_refs()}
    assert cited, "the flow cites something"
    assert cited <= allowed, "and only segments this document produced"
    assert response.traceability.coverage.allowed_segment_count == 32


def test_a_skeleton_answer_fails_the_run_with_an_actionable_reason(
    db_session: Session, pdf_project: uuid.UUID
) -> None:
    """Defect B end to end: the captured answer no longer reaches the database.

    The run stops saying what the answer was missing, instead of persisting
    three empty screens or failing later on a dangling reference.

    **It now spends one repair first.** The document stages carry their own
    repair budget of 1 (`flow_document_repair_attempts`), because this exact
    rejection is recoverable - a real 31-segment run was lost to it at the
    global zero. A model that returns the skeleton twice therefore costs two
    calls and still fails, which is the bound that makes allowing the repair
    safe: the answer is never accepted, only re-asked once.
    """
    captured = captured_single_pass_answer()
    skeleton = {key: value for key, value in captured.items() if key != "navigation"}
    service = FlowReconstructionService(provider=FakeProvider(skeleton, skeleton))

    with pytest.raises(LLMError) as exc:
        service.reconstruct(db_session, project_id=pdf_project)

    assert "did not validate against the requested schema" in str(exc.value)
    assert db_session.query(FlowVersion).count() == 0, "nothing was persisted"
    assert [call.purpose for call in service.provider.calls] == [  # type: ignore[attr-defined]
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE1_REPAIR_PURPOSE,
    ], "the first attempt and one repair, never more"


def test_the_repair_budget_can_be_set_back_to_fail_fast(
    db_session: Session, pdf_project: uuid.UUID
) -> None:
    """The previous behaviour is one setting away, and still exact.

    At `flow_document_repair_attempts=0` the skeleton fails on the first call
    with nothing re-asked - which is what shipped before, and what an operator
    who wants a failure reported rather than retried should set.
    """
    from app.config import Settings

    captured = captured_single_pass_answer()
    skeleton = {key: value for key, value in captured.items() if key != "navigation"}
    service = FlowReconstructionService(
        provider=FakeProvider(skeleton),
        settings=Settings(_env_file=None, flow_document_repair_attempts=0),
    )

    with pytest.raises(LLMError):
        service.reconstruct(db_session, project_id=pdf_project)

    assert len(service.provider.calls) == 1  # type: ignore[attr-defined]


def test_the_refusal_is_the_kind_a_repair_round_can_act_on() -> None:
    """A `ValidationError` at parse time, carrying what is missing.

    That is precisely the failure `app.llm.gemini` marks repairable and hands
    to the bounded loop with `output_problems` attached - so at a repair
    budget above zero this draft is re-asked with the reason, and at zero it
    fails loudly. The provider's own classification has its own suite; what
    is pinned here is that the document floor raises the error that reaches
    it.
    """
    captured = captured_single_pass_answer()
    skeleton = {key: value for key, value in captured.items() if key != "navigation"}

    with pytest.raises(ValidationError) as exc:
        DocumentFlowDraft.model_validate(skeleton)

    # Six `missing` errors, one per screen per owed key - still a
    # `ValidationError` at parse time, which is exactly what
    # `app.llm.gemini` marks repairable and hands to the bounded loop with
    # `output_problems` attached. What reaches the repair prompt is now *which
    # keys* each screen owes rather than a count for the whole draft.
    assert exc.value.error_count() == 6
    assert {error["type"] for error in exc.value.errors()} == {"missing"}


def test_the_document_repair_prompt_names_what_was_missing() -> None:
    """A re-ask is told to add, not to rename - and never to invent."""
    from app.flow.document import build_document_screens_repair_prompt

    original = build_document_screens_prompt(FlowPromptContext(project_name="Doc"), pdf_segments())
    repair = build_document_screens_repair_prompt(
        original,
        problems=["the draft declares 0 element(s) across 3 screen(s)"],
        previous_json='{"screens": []}',
    )

    assert "0 element(s) across 3 screen(s)" in repair.user
    assert "means ADDING" in repair.user
    assert "never invent a control the document does not mention" in repair.user
    assert "Do not produce navigation" in repair.user
    assert repair.prompt_version == original.prompt_version


# --- 4. routing: only a document takes it ------------------------------------


def test_a_document_is_selected_by_its_absence_of_observations(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The selector, read from the project's own segments."""
    seed_document(db_session, project_id)
    # The shared capture fixture's thin screen *omits* `elements` and `actions`,
    # which the capture path's permissive `Screen` accepts and the document
    # decoder is no longer allowed to do - so they are stated as empty here.
    # Same citations, same flow, same selector under test: what changed is only
    # that "nothing on this screen" is now said rather than implied.
    draft = draft_data()
    for screen in draft["screens"]:
        screen.setdefault("elements", [])
        screen.setdefault("actions", [])
    service = FlowReconstructionService(provider=FakeProvider(draft, canonical_navigation()))

    service.reconstruct(db_session, project_id=project_id)

    assert [call.purpose for call in calls_of(service)] == [
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
    ]


def test_a_recorded_walkthrough_keeps_its_own_path(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The protected branch, unchanged: a capture never reaches the new one."""
    from tests.completeness_fixtures import complete_draft_data, complete_navigation_data
    from tests.test_flow_staged import with_actions

    seed_walkthrough(db_session, project_id)
    data = complete_draft_data()
    service = FlowReconstructionService(
        provider=FakeProvider(
            FlowDraft.model_validate(data), *with_actions(data), complete_navigation_data()
        )
    )

    service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in calls_of(service)]
    assert purposes[0] == STAGE1_PURPOSE
    assert purposes[-1] == STAGE2_PURPOSE
    assert DOCUMENT_STAGE1_PURPOSE not in purposes
    assert DOCUMENT_STAGE2_PURPOSE not in purposes


def test_the_capture_and_document_predicates_are_mutually_exclusive(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """One project, one path. Asserted on the predicates, not on a run."""
    service = FlowReconstructionService(provider=FakeProvider())

    seed_walkthrough(db_session, project_id)
    capture = service._load_scope(db_session, project_id=project_id, document_ids=None)
    assert service._uses_staged_generation(capture) is True
    assert service._reconstructs_a_document(capture) is False
    assert capture.evidence.screens, "a capture observes screens"


def test_a_document_project_observes_nothing(db_session: Session, project_id: uuid.UUID) -> None:
    evidence = SourceEvidence.from_segments(pdf_segments())

    assert evidence.screens == {}
    assert evidence.is_empty


def test_turning_the_setting_off_returns_a_document_to_one_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The documented opt-out still works, for both input kinds."""
    from tests.test_flow_staged import canonical_flow

    seed_document(db_session, project_id)
    service = FlowReconstructionService(
        provider=FakeProvider(canonical_flow()),
        settings=Settings(_env_file=None, flow_staged_generation=False),
    )

    service.reconstruct(db_session, project_id=project_id)

    assert [call.purpose for call in calls_of(service)] == [PURPOSE]


# --- 5. the capture path's prompts are untouched -----------------------------


def test_the_walkthrough_prompt_versions_are_unchanged() -> None:
    """9/3/6 and the single-pass 6, with the document path versioned apart.

    What this guards is that *document-path* work never moves a capture-path
    version, which is why the numbers are written out rather than compared to
    themselves. They move when the capture path's own text changes: stage 1 to 9
    and stage 1b to 3 when the interaction checklist became grouped
    (`app.flow.prompt.render_interaction_groups`). `tests/test_flow_prompt.py`
    holds the reason for each bump.

    The document version has since moved four times on its own - to 2 when the
    optional `supporting_quotes` field was added, to 3 when the element and
    action floors were stated as two separate requirements, to 4 when `elements`
    and `actions` became required in the request, and to 5 when `source_refs`
    became required on every claim the traceability gate blocks on
    (`app.flow.references`). Every one is exactly the separation this test
    exists to demonstrate: a document-path change bumps the document prompt and
    leaves all four capture-path versions where they were.
    """
    assert (STAGE1_PROMPT_VERSION, STAGE1B_PROMPT_VERSION, STAGE2_PROMPT_VERSION) == (9, 3, 6)
    assert PROMPT_VERSION == 6
    assert DOCUMENT_STAGE1_PROMPT_VERSION == 5


def test_the_document_prompt_shares_no_task_text_with_the_capture_stages() -> None:
    """Separate text, so editing one can never move the other.

    The catalogue, the traceability rules and the system prompt are shared -
    deliberately, they are the contract both paths answer - and only the TASK
    differs.
    """
    from app.flow.prompt import build_stage1_prompt

    segments = pdf_segments()
    context = FlowPromptContext(project_name="Doc")
    document = build_document_screens_prompt(context, segments)
    capture = build_stage1_prompt(context, segments)

    document_task = document.user.split("\n\nTASK\n\n")[1]
    capture_task = capture.user.split("\n\nTASK\n\n")[1]
    assert document_task != capture_task
    assert "OBSERVED SCREENS" not in document.user, "no fabricated observations"
    assert document.user.split("\n\nTASK\n\n")[0] == capture.user.split("\n\nTASK\n\n")[0]
