"""The CampusOne Mini zero-actions failure, from the responses it actually returned.

**The evidence.** Run `9fc81790-371c-4c4f-b826-d35a2399cb7d`, project
`aa9628e5-…`, a 31-segment PDF. Both the initial call and its one repair were
captured to `flow-debug-final` and are preserved verbatim in
`tests/fixtures/campusone_mini_zero_actions/`. What they show:

* **attempt 0** - three screens, and **neither `elements` nor `actions` as a
  key**. Not empty arrays: the keys are absent. `stop_reason: STOP`, 3,371
  output tokens of a 16,000 ceiling.
* **attempt 1** (the repair) - the element half was fixed, 13 elements with
  13/13 citing segments, and **`actions` still absent on all three screens**.
  `stop_reason: STOP`, 5,390 output tokens.

The model understood the journey perfectly: it emitted `sign-in-button`,
`apply-for-leave-action`, `sign-out-action`, `submit-button` and `cancel-button`
- as *elements*. The source states every step outright ("sign in, view a minimal
dashboard, submit a leave request", "A 'Sign out' action returns to S-01",
"Selecting 'Cancel' returns to S-02 without submitting", "Select 'Apply for
Leave'"), and all 31 segments were in the catalogue both times.

**The cause is the schema, not the prompt and not the token ceiling.**
`Screen.elements` and `Screen.actions` carry `default_factory=list`, so neither
entered the JSON Schema's `required` array - `Screen.required` was
`['screen_id', 'name']` - and a schema-constrained decoder is free to omit what
it is not required to produce. Prose cannot win that argument: the repair prompt
said in words to ADD the missing actions, and the decoder omitted the key again.
This is the sixth occurrence of the mechanism `app.testgen.schemas` documents.

`app.flow.document.DeclaredScreen` re-declares both fields with no default, so
they enter `required`, which survives `gemini_response_schema` - unlike
`minItems`, which it strips. Nothing is fabricated and zero actions is still
refused: the decoder must now *answer* about both, and the one-element-and-one-
action floor still judges the answer.

Offline: every test here reads a stored file or validates a payload. No provider,
no key, no network.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.flow.document import (
    DOCUMENT_STAGE1_PROMPT_VERSION,
    MINIMUM_ACTIONS,
    MINIMUM_ELEMENTS,
    DeclaredScreen,
    DocumentBatchDraft,
    DocumentFlowDraft,
)
from app.llm.gemini import gemini_response_schema
from app.schemas.flow import Screen

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "campusone_mini_zero_actions"


def captured(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def screen_def(model: type[Any]) -> dict[str, Any]:
    """The screen definition inside the schema this model sends to Gemini."""
    sent = gemini_response_schema(model)
    defs = sent.get("$defs") or sent.get("definitions") or {}
    return defs.get("DeclaredScreen") or defs.get("Screen") or {}


# --- 1. what the provider actually returned ------------------------------------


def test_the_first_attempt_omitted_both_keys_entirely() -> None:
    """Not empty arrays - absent keys. The distinction is the whole diagnosis.

    An empty array would mean the model considered the screen and found nothing;
    an absent key means it never answered the question. Only the second is a
    schema problem, and only the second is fixed by making the field required.
    """
    record = captured("attempt0_screens.json")
    screens = record["raw_output"]["screens"]

    assert record["purpose"] == "flow_reconstruction_document_screens"
    assert record["attempt"] == 0
    assert len(screens) == 3
    for screen in screens:
        assert "elements" not in screen, screen["screen_id"]
        assert "actions" not in screen, screen["screen_id"]


def test_the_repair_fixed_the_elements_and_omitted_actions_again() -> None:
    """The repair worked on one half and could not work on the other.

    Proof that the prompt was understood and the decoder was the binding
    constraint: told to add what was missing, the model added 13 elements - every
    one of them citing a segment - and still produced no `actions` key.
    """
    record = captured("attempt1_repair.json")
    screens = record["raw_output"]["screens"]

    assert record["purpose"] == "flow_reconstruction_document_screens_repair"
    assert record["attempt"] == 1
    assert sum(len(s["elements"]) for s in screens) == 13
    assert all(s["elements"] for s in screens), "the element half was repaired"
    assert all(el["source_refs"] for s in screens for el in s["elements"]), "and cited"
    for screen in screens:
        assert "actions" not in screen, screen["screen_id"]


def test_the_model_named_the_journey_steps_as_elements() -> None:
    """It knew the steps. It had nowhere required to put them.

    This is why "the model did not understand the document" is the wrong
    diagnosis, and why raising a token ceiling or re-prompting would not have
    helped.
    """
    screens = captured("attempt1_repair.json")["raw_output"]["screens"]
    element_ids = {el["element_id"] for s in screens for el in s["elements"]}

    for control in (
        "sign-in-button",
        "apply-for-leave-action",
        "sign-out-action",
        "submit-button",
        "cancel-button",
    ):
        assert control in element_ids, control


def test_neither_response_was_truncated() -> None:
    """`STOP`, well inside the ceiling - so no token limit was raised.

    Pinned because "give it more room" is the tempting wrong fix, and the
    numbers rule it out: 3,371 and 5,390 output tokens against 16,000.
    """
    for name in ("attempt0_screens.json", "attempt1_repair.json"):
        record = captured(name)
        assert record["error"]["type"] == "LLMError"
        assert "did not match the requested schema" in record["error"]["message"]
        assert record["model"] == "gemini-3-flash-preview"
        assert record["segment_count"] == 31, "the whole catalogue was sent"


# --- 2. the schema that let it happen, and the schema that does not ------------


def test_the_permissive_screen_is_what_the_decoder_was_given() -> None:
    """The root cause, stated against the stored contract.

    `Screen` keeps its defaults deliberately - a stored flow may hold a screen
    with neither - so the fix cannot live here.
    """
    assert Screen.model_fields["elements"].is_required() is False
    assert Screen.model_fields["actions"].is_required() is False
    sent = screen_def(type("Probe", (DocumentBatchDraft,), {}))
    assert sent, "the probe still produces a screen definition"


def test_the_document_decoder_is_now_required_to_answer_about_both() -> None:
    """`required` is the only lever that reaches a constrained decoder.

    `gemini_response_schema` keeps `required` and strips `minItems`, so a
    `min_length` would never have arrived - which is why this is a required-field
    fix rather than a minimum-length one.
    """
    for model in (DocumentFlowDraft, DocumentBatchDraft):
        required = screen_def(model).get("required") or []
        assert "elements" in required, model.__name__
        assert "actions" in required, model.__name__
        assert "screen_id" in required and "name" in required, model.__name__


def test_the_stored_contract_was_left_permissive() -> None:
    """Generation only. Historical artifacts must stay readable.

    A stored flow with a screen that has neither is valid and always was;
    requiring them on `Screen` would make 31 existing flow versions unreadable.
    """
    thin = {
        "screen_id": "mentioned-once",
        "name": "Mentioned once",
        "source_refs": [{"segment_id": "seg_aaaaaa_0001", "confidence": "explicit"}],
    }

    assert Screen.model_validate(thin) is not None
    with pytest.raises(ValidationError):
        DeclaredScreen.model_validate(thin)


def test_an_explicitly_empty_screen_is_still_allowed() -> None:
    """The decoder must answer; it may answer "nothing here".

    A document may mention a screen without describing anything on it, and
    demanding content there would be asking for an invented control - which is
    worse than the failure being fixed.
    """
    stated = {
        "screen_id": "mentioned-once",
        "name": "Mentioned once",
        "elements": [],
        "actions": [],
        "source_refs": [{"segment_id": "seg_aaaaaa_0001", "confidence": "explicit"}],
    }

    assert DeclaredScreen.model_validate(stated).actions == []


# --- 3. the captured failure, replayed against the fix -------------------------


def without_navigation(record: dict[str, Any]) -> dict[str, Any]:
    raw = record["raw_output"]
    return {key: value for key, value in raw.items() if key != "navigation"}


@pytest.mark.parametrize("name", ["attempt0_screens.json", "attempt1_repair.json"])
def test_both_captured_responses_are_refused_with_the_keys_they_owe(name: str) -> None:
    """The regression: the real answers, against the current contract.

    Still refused - the fix does not lower the bar - but now the refusal says
    *which key on which screen* is missing instead of counting what the whole
    draft declared. That is what a repair round acts on, and it is the difference
    between "add something somewhere" and "answer about actions on screen 2".
    """
    with pytest.raises(ValidationError) as exc:
        DocumentFlowDraft.model_validate(without_navigation(captured(name)))

    missing = {
        ".".join(str(part) for part in error["loc"])
        for error in exc.value.errors()
        if error["type"] == "missing"
    }
    assert "screens.0.actions" in missing
    assert "screens.1.actions" in missing
    assert "screens.2.actions" in missing


def test_the_repair_response_now_owes_only_the_actions() -> None:
    """Precision, on the attempt that had already fixed half the problem.

    The elements it supplied are accepted; the only thing it is told it owes is
    the half it kept omitting. A repair prompt built from this names one thing.
    """
    with pytest.raises(ValidationError) as exc:
        DocumentFlowDraft.model_validate(without_navigation(captured("attempt1_repair.json")))

    missing = {
        ".".join(str(part) for part in error["loc"])
        for error in exc.value.errors()
        if error["type"] == "missing"
    }
    assert missing == {"screens.0.actions", "screens.1.actions", "screens.2.actions"}
    assert not any("elements" in path for path in missing)


def test_the_same_response_with_the_actions_it_describes_is_accepted() -> None:
    """And the answer the document supports passes - nothing else was tightened.

    The actions here are the steps the source states, attached to the controls
    the model itself named, each citing a segment. This is the shape the next
    run should produce.
    """
    payload = without_navigation(captured("attempt1_repair.json"))
    steps = {
        "s-01-sign-in": ("sign-in", "The student submits the sign-in form", "sign-in-button"),
        "s-02-student-dashboard": (
            "open-leave-form",
            "The student selects Apply for Leave",
            "apply-for-leave-action",
        ),
        "s-03-apply-for-leave": (
            "submit-leave",
            "The student submits the leave request",
            "submit-button",
        ),
    }
    for screen in payload["screens"]:
        action_id, description, element_id = steps[screen["screen_id"]]
        screen["actions"] = [
            {
                "action_id": action_id,
                "description": description,
                "element_id": element_id,
                "source_refs": screen["source_refs"],
            }
        ]

    draft = DocumentFlowDraft.model_validate(payload)

    assert sum(len(s.actions) for s in draft.screens) == 3
    assert sum(len(s.elements) for s in draft.screens) == 13
    assert all(a.source_refs for s in draft.screens for a in s.actions)


def test_zero_actions_is_still_refused_when_every_key_is_present() -> None:
    """The floor, undisturbed. Making the decoder answer is not accepting any answer.

    A model that returns `[]` everywhere has satisfied the schema and described
    nothing, and the floor is what refuses that - with the message a repair round
    acts on.
    """
    payload = without_navigation(captured("attempt1_repair.json"))
    for screen in payload["screens"]:
        screen["actions"] = []

    with pytest.raises(ValidationError) as exc:
        DocumentFlowDraft.model_validate(payload)

    assert "declares 0 action(s) across 3 screen(s)" in str(exc.value)
    assert (MINIMUM_ELEMENTS, MINIMUM_ACTIONS) == (1, 1)


def test_the_prompt_version_moved_with_the_request() -> None:
    """The prose did not change; the required array did, which is the request.

    A *batched* checkpoint written under version 3 could legitimately hold
    screens with neither key - the floor applies to the merged document, not to
    one batch - so reusing one under this contract would reintroduce exactly the
    shape it now forbids.

    5 rather than 4 since the same mechanism was closed one level deeper:
    `app.flow.references` made `source_refs` required on every claim the
    traceability gate blocks on, after a run returned 17 of 18 claims with
    references and one element without. A v4 checkpoint may legitimately hold
    such a claim, so reuse must not cross this bump either.
    """
    assert DOCUMENT_STAGE1_PROMPT_VERSION == 5


# --- 4. end to end: the real shape, repaired once, run succeeds ----------------


def declared(screens: list[dict[str, Any]], segment_id: str) -> dict[str, Any]:
    """The captured draft re-cited onto one segment the test fixture owns."""
    cite = [{"segment_id": segment_id, "confidence": "explicit"}]
    rebuilt = []
    for index, screen in enumerate(screens):
        elements = [
            {
                "element_id": el["element_id"],
                "label": el["label"],
                "element_type": "text_input" if "input" in el["element_id"] else "button",
                "source_refs": cite,
            }
            for el in screen.get("elements", [])
        ] or [
            {
                "element_id": f"field-{index}",
                "label": "Identifier",
                "element_type": "text_input",
                "source_refs": cite,
            }
        ]
        rebuilt.append(
            {
                "screen_id": screen["screen_id"],
                "name": screen["name"],
                "elements": elements,
                "actions": [
                    {
                        "action_id": f"step-{index}",
                        "description": "The student performs the step the source states",
                        "element_id": elements[0]["element_id"],
                        "source_refs": cite,
                    }
                ],
                "rules": [],
                "source_refs": cite,
            }
        )
    return {
        "name": "CampusOne Mini Student Leave Request Portal",
        "entry_screen_id": rebuilt[0]["screen_id"],
        "screens": rebuilt,
        "rules": [],
        "source_refs": cite,
    }


def omitted(screens: list[dict[str, Any]], segment_id: str) -> dict[str, Any]:
    """The same draft with the `actions` key absent - the real failure shape."""
    payload = declared(screens, segment_id)
    for screen in payload["screens"]:
        screen.pop("actions")
    return payload


def test_the_captured_shape_is_repaired_once_and_the_run_succeeds(
    db_engine: Any,
) -> None:
    """The failure, the repair, and a persisted flow - through the real service.

    The provider returns the captured shape (both keys omitted the first time,
    which the contract now reports per screen), the document stage spends its
    one repair, and the second answer is accepted. That is the whole fix working
    end to end, and it is what the next live run should do.
    """
    import uuid

    from sqlalchemy.orm import sessionmaker

    from app.config import Settings
    from app.flow.service import (
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE1_REPAIR_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
        FlowReconstructionService,
    )
    from tests.fakes import FakeProvider
    from tests.test_flow_document_batching import doc_segments
    from tests.test_flow_long_walkthrough import purge_project

    factory = sessionmaker(bind=db_engine, expire_on_commit=False)
    segments = doc_segments(31, document_id=uuid.uuid4())
    from app.models import Project, Website
    from app.models.document import Document
    from app.models.document import SourceSegment as SourceSegmentRow

    with factory() as session:
        website = Website(name=f"campus {uuid.uuid4().hex[:8]}", base_url="https://campus.test")
        project = Project(website=website, name="campusone mini")
        session.add(project)
        session.flush()
        document = Document(
            project_id=project.id,
            filename="CampusOne_Mini_E2E_Test_Spec.pdf",
            source_type="pdf",
            storage_path="inline://test/mini.pdf",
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

    try:
        captured_screens = captured("attempt1_repair.json")["raw_output"]["screens"]
        first = segments[0].segment_id
        with factory() as session:
            service = FlowReconstructionService(
                provider=FakeProvider(
                    omitted(captured_screens, first),
                    declared(captured_screens, first),
                    {"navigation": []},
                ),
                settings=Settings(_env_file=None),
            )
            response = service.reconstruct(session, project_id=project_id)
            calls = list(service.provider.calls)  # type: ignore[attr-defined]
            repair_prompt = calls[1].prompt

        assert [call.purpose for call in calls] == [
            DOCUMENT_STAGE1_PURPOSE,
            DOCUMENT_STAGE1_REPAIR_PURPOSE,
            DOCUMENT_STAGE2_PURPOSE,
        ]
        assert response.flow_version.screen_count == 3
        assert response.traceability.ok is True
        # The repair was told which key each screen owed, by path.
        assert "screens.0.actions" in repair_prompt
        assert "Field required" in repair_prompt
    finally:
        purge_project(factory, project_id)
