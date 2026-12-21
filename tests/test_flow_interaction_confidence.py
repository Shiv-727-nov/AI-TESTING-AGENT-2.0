"""Confidence in a recorded interaction, through the screen-identity fold.

The retry of the DemoBlaze walkthrough got past control coverage and failed on
provenance instead:

    screens[0].actions[1].source_refs[0]: downgraded_interaction —
    seg_147cb9_0004 records this interaction outright, so the action
    'select_samsung_galaxy_s7' must cite it with confidence "explicit" and no
    `inference_reason`.

The model's own reason says what happened: *"The interaction occurs on
index.html, which corresponds to the home screen in this application."* That
page was recorded under two keys, `home` for `/` and `index.html` for
`/index.html`, and `canonical_screen_key` folds them into one screen - while
the segment text keeps the key it was recorded with, also deliberately. So
stage 1b was handed `SCREEN [home]` above two segments reading `On screen
"index.html"`, reconciled them, and recorded the reconciliation as an inference
*about the interaction*. The third interaction on that screen, the one whose
segment says `home`, stayed explicit. The correlation is exact.

The validator was right and is unchanged. The fix is at the two places the
wrong value came from:

* the request now states which recorded keys are one screen, and rule 11 says
  that reconciling them is an observation about screen identity rather than
  about any interaction;
* `ground_interaction_confidence` settles the question from the evidence,
  because whether a segment records an interaction is a fact of the capture's
  metadata and not a judgement - and it settles *only* that, reporting every
  reference it touches.

These tests use the real capture and the real rejected answer, and pin the
things that must stay true: an action that genuinely infers something keeps its
confidence, an action supported by no recorded interaction is untouched, and
confidence in a screen's identity is a different claim living somewhere else.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import CompletenessError
from app.flow.completeness import (
    SourceEvidence,
    check_interaction_confidence,
    ground_interaction_confidence,
)
from app.flow.prompt import (
    STAGE1B_SYSTEM_PROMPT,
    FlowPromptContext,
    build_screen_actions_prompt,
)
from app.flow.service import FlowReconstructionService
from app.flow.staged import ScreenActions
from app.schemas.enums import SourceConfidence
from app.schemas.flow import Action, Screen
from app.schemas.source import SourceSegment
from tests.fakes import FakeProvider
from tests.test_flow_service import versions_of
from tests.test_flow_walkthrough_screen_identity import (
    action as recorded_action,
)
from tests.test_flow_walkthrough_screen_identity import (
    capture_of,
    observation_segments,
    screen,
    seed_capture,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "walkthrough_omitted_controls"

#: The two references the live run was refused for, and the reason it gave.
DOWNGRADED = {"seg_147cb9_0004", "seg_147cb9_0005"}
SCREEN_IDENTITY_REASON = (
    "The interaction occurs on index.html, which corresponds to the home "
    "screen in this application."
)


def reported_segments() -> list[SourceSegment]:
    return [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]


def reported_actions() -> ScreenActions:
    """The stage-1b answer the retry actually produced."""
    return ScreenActions.model_validate(
        json.loads((FIXTURES / "rejected_stage1b_actions.json").read_text(encoding="utf-8"))
    )


def reported_problems() -> list[dict[str, Any]]:
    return json.loads((FIXTURES / "rejected_stage1b_problems.json").read_text(encoding="utf-8"))


def ref(segment_id: str, confidence: str = "explicit", reason: str | None = None) -> dict:
    payload: dict[str, Any] = {"segment_id": segment_id, "confidence": confidence}
    if reason is not None:
        payload["inference_reason"] = reason
    return payload


def home_screen(actions: list[Action]) -> Screen:
    """The home screen of the reported capture, carrying `actions`."""
    return Screen.model_validate(
        {
            "screen_id": "home",
            "name": "STORE",
            "source_refs": [ref("seg_147cb9_0000")],
            "elements": [
                {
                    "element_id": element_id,
                    "label": element_id,
                    "element_type": "button",
                    "source_refs": [ref("seg_147cb9_0000")],
                }
                for element_id in ("link_home", "div_samsung_galaxy", "link_generic")
            ],
            "actions": actions,
        }
    )


def action_of(**overrides: Any) -> Action:
    payload: dict[str, Any] = {
        "action_id": "do-something",
        "description": "The user does something",
        "source_refs": [ref("seg_147cb9_0004")],
    }
    payload.update(overrides)
    return Action.model_validate(payload)


# --- 1. the reported failure, from the run's own record -----------------------


def test_the_fold_is_what_the_two_downgraded_interactions_have_in_common() -> None:
    """The root cause, stated as the correlation it is.

    One page under two recorded keys. The interaction whose segment names the
    canonical key stayed explicit; both whose segments name the other key were
    downgraded, and the model's reason names that key outright.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    assert evidence.recorded_keys["home"] == ("home", "index.html")

    texts = {segment.segment_id: segment.text for segment in reported_segments()}
    for reference in (r for action in reported_actions().actions for r in action.source_refs):
        names_other_key = 'screen "index.html"' in texts[reference.segment_id]
        downgraded = reference.confidence is SourceConfidence.INFERRED
        assert downgraded == names_other_key, reference.segment_id
        if downgraded:
            assert reference.inference_reason == SCREEN_IDENTITY_REASON

    # And the screens with a single recorded key are unaffected, which is why
    # only this one screen's actions were refused.
    assert evidence.recorded_keys["prod.html"] == ("prod.html",)
    assert evidence.recorded_keys["cart.html"] == ("cart.html",)


def test_the_recorded_answer_reproduces_the_reported_problems() -> None:
    """The validator's verdict, from the real answer and the real segments."""
    evidence = SourceEvidence.from_segments(reported_segments())

    problems = check_interaction_confidence([home_screen(reported_actions().actions)], evidence)

    assert [problem.kind.value for problem in problems] == [
        "downgraded_interaction",
        "downgraded_interaction",
    ]
    assert {segment_id for problem in problems for segment_id in problem.segment_ids} == DOWNGRADED
    assert [problem.path for problem in problems] == [
        stored["path"] for stored in reported_problems()
    ]


def test_grounding_settles_both_references_and_reports_them() -> None:
    """The fix on the answer that failed: accepted, and nothing hidden.

    Both references become explicit with no reason, the third is left as it
    already was, and each change is reported with the explanation it replaced -
    which is a true observation about the screen, preserved rather than lost.
    """
    evidence = SourceEvidence.from_segments(reported_segments())

    actions, adjustments = ground_interaction_confidence(reported_actions().actions, evidence)

    assert check_interaction_confidence([home_screen(actions)], evidence) == []
    assert all(
        reference.confidence is SourceConfidence.EXPLICIT and reference.inference_reason is None
        for action in actions
        for reference in action.source_refs
    )
    assert {adjustment.segment_id for adjustment in adjustments} == DOWNGRADED
    assert {adjustment.action_id for adjustment in adjustments} == {
        "select_samsung_galaxy_s7",
        "click_generic_link",
    }
    assert all(adjustment.dropped_reason == SCREEN_IDENTITY_REASON for adjustment in adjustments)
    assert [adjustment.to_dict()["segment_id"] for adjustment in adjustments] == [
        "seg_147cb9_0004",
        "seg_147cb9_0005",
    ]


def test_grounding_changes_nothing_else_about_the_answer() -> None:
    """Segment IDs, action IDs, descriptions, elements and order all survive.

    The one value that changes is the confidence of a reference whose segment
    records the interaction. An adjustment that quietly dropped a citation
    would be a far worse bug than the one it fixed.
    """
    original = reported_actions().actions
    evidence = SourceEvidence.from_segments(reported_segments())

    actions, _ = ground_interaction_confidence(original, evidence)

    assert [a.action_id for a in actions] == [a.action_id for a in original]
    assert [a.description for a in actions] == [a.description for a in original]
    assert [a.element_id for a in actions] == [a.element_id for a in original]
    assert [[r.segment_id for r in a.source_refs] for a in actions] == [
        [r.segment_id for r in a.source_refs] for a in original
    ]


def test_the_reference_that_was_already_explicit_is_the_same_object() -> None:
    """Untouched means untouched: no rewrite where there is nothing to settle."""
    original = reported_actions().actions
    evidence = SourceEvidence.from_segments(reported_segments())

    actions, _ = ground_interaction_confidence(original, evidence)

    assert actions[0] is original[0], "no change, no copy"
    assert actions[1] is not original[1]


# --- 2. what grounding must not touch ----------------------------------------


def test_an_inference_from_a_screen_observation_keeps_its_confidence() -> None:
    """Only a *recorded interaction* is a matter of record.

    An action may legitimately derive something from a screen listing - that is
    an inference, and the segment it cites records no interaction, so the
    reference and its reason are left exactly as the model wrote them.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    reason = "The product list implies a catalogue view the capture never clicks."
    inferred = action_of(
        action_id="browse-catalogue",
        source_refs=[ref("seg_147cb9_0000", "inferred", reason)],
    )

    actions, adjustments = ground_interaction_confidence([inferred], evidence)

    assert adjustments == []
    assert actions[0] is inferred
    assert actions[0].source_refs[0].confidence is SourceConfidence.INFERRED
    assert actions[0].source_refs[0].inference_reason == reason


def test_an_action_supported_by_no_recorded_interaction_is_untouched() -> None:
    """Nothing in the evidence makes this action explicit, so nothing does.

    The segment is a navigation observation: it records a movement, not an
    interaction. `check_interaction_confidence` makes no demand of it either,
    so the two agree.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    assert "seg_147cb9_0002" in evidence.navigations
    assert "seg_147cb9_0002" not in evidence.interactions

    unsupported = action_of(
        action_id="arrive",
        source_refs=[ref("seg_147cb9_0002", "inferred", "Derived from the navigation.")],
    )

    actions, adjustments = ground_interaction_confidence([unsupported], evidence)

    assert adjustments == []
    assert actions[0].source_refs[0].confidence is SourceConfidence.INFERRED
    assert check_interaction_confidence([home_screen([actions[0]])], evidence) == []


def test_a_merged_action_is_settled_reference_by_reference() -> None:
    """One action, two citations, two different answers.

    The recorded interaction becomes explicit; the screen observation it also
    cites stays inferred with its reason. Confidence describes a reference, not
    an action, and grounding respects that distinction.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    reason = "The field's purpose is read from the screen listing, not from the click."
    merged = action_of(
        action_id="fill-and-read",
        source_refs=[
            ref("seg_147cb9_0004", "inferred", SCREEN_IDENTITY_REASON),
            ref("seg_147cb9_0000", "inferred", reason),
        ],
    )

    actions, adjustments = ground_interaction_confidence([merged], evidence)
    settled, kept = actions[0].source_refs

    assert [a.segment_id for a in adjustments] == ["seg_147cb9_0004"]
    assert settled.confidence is SourceConfidence.EXPLICIT
    assert settled.inference_reason is None
    assert kept.confidence is SourceConfidence.INFERRED
    assert kept.inference_reason == reason


def test_a_screens_own_citation_may_still_be_inferred() -> None:
    """Where an inference about screen identity legitimately belongs.

    Reconciling two recorded keys into one named screen *is* an inference - and
    it is an inference about the screen. Grounding reads and writes actions
    only, so the screen's own reference keeps the confidence and the
    explanation stage 1 gave it.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    reason = 'Served at both "/" and "/index.html"; named once as the home screen.'
    screen_claim = Screen.model_validate(
        {
            "screen_id": "home",
            "name": "STORE",
            "source_refs": [ref("seg_147cb9_0000", "inferred", reason)],
            "actions": [action_of(source_refs=[ref("seg_147cb9_0004", "inferred", "x")])],
        }
    )

    actions, adjustments = ground_interaction_confidence(screen_claim.actions, evidence)
    grounded = screen_claim.model_copy(update={"actions": actions})

    assert len(adjustments) == 1
    assert grounded.source_refs[0].confidence is SourceConfidence.INFERRED
    assert grounded.source_refs[0].inference_reason == reason
    assert check_interaction_confidence([grounded], evidence) == []


def test_grounding_is_idempotent_and_empty_input_is_safe() -> None:
    """Twice is once, and no actions is no work."""
    evidence = SourceEvidence.from_segments(reported_segments())

    once, first = ground_interaction_confidence(reported_actions().actions, evidence)
    twice, second = ground_interaction_confidence(once, evidence)

    assert len(first) == 2 and second == []
    assert [r.confidence for a in twice for r in a.source_refs] == [
        r.confidence for a in once for r in a.source_refs
    ]
    assert ground_interaction_confidence([], evidence) == ([], [])


def test_the_validator_still_refuses_a_downgrade_it_is_given() -> None:
    """The rule is not softened: the check is unchanged and still fires.

    Grounding runs before the check in the pipeline, so the check never sees a
    downgraded reference in practice - but it still refuses one, which is what
    keeps the single-pass path and every later gate honest.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    downgraded = home_screen(
        [action_of(source_refs=[ref("seg_147cb9_0004", "inferred", SCREEN_IDENTITY_REASON)])]
    )

    problems = check_interaction_confidence([downgraded], evidence)

    assert [problem.kind.value for problem in problems] == ["downgraded_interaction"]
    assert "normalising a screen's name is not a reason" in problems[0].detail


@pytest.mark.parametrize(
    ("segment_ids", "confidence"),
    [
        (["seg_147cb9_0004"], "inferred"),
        (["seg_147cb9_0004", "seg_147cb9_0005"], "inferred"),
        (["seg_147cb9_0000"], "inferred"),
        (["seg_147cb9_0002"], "inferred"),
        (["seg_147cb9_0004", "seg_147cb9_0000"], "inferred"),
        (["seg_147cb9_0004"], "explicit"),
        (["seg_147cb9_0018", "seg_147cb9_0020"], "inferred"),
    ],
)
def test_grounding_leaves_nothing_for_the_check_to_find(
    segment_ids: list[str], confidence: str
) -> None:
    """The invariant that keeps the remedy and the rule in step.

    Grounding fires on exactly the condition the check fires on - the segment
    is in `evidence.interactions` - so after grounding there is never a
    `downgraded_interaction` left, and a reference the check does not care
    about is never touched. Checked over several shapes rather than argued:
    recorded interactions, a screen observation, a navigation, and mixtures.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    # `SourceRef` only allows a reason on an inferred reference, so the
    # explicit case carries none - which is the shape it has in practice.
    reason = "why" if confidence == "inferred" else None
    given = action_of(
        source_refs=[ref(segment_id, confidence, reason) for segment_id in segment_ids]
    )

    actions, adjustments = ground_interaction_confidence([given], evidence)

    assert check_interaction_confidence([home_screen(actions)], evidence) == []
    # And nothing beyond that condition moved.
    expected = {
        segment_id
        for segment_id in segment_ids
        if segment_id in evidence.interactions and confidence != "explicit"
    }
    assert {adjustment.segment_id for adjustment in adjustments} == expected
    untouched = [
        reference for reference in actions[0].source_refs if reference.segment_id not in expected
    ]
    assert all(
        reference.confidence.value == confidence and reference.inference_reason is not None
        for reference in untouched
        if confidence == "inferred"
    )


# --- 3. the request states the fold ------------------------------------------


def folded_capture() -> dict[str, Any]:
    """One page served at `/` and at `/index.html`, interacted with on both."""
    controls = [("button", "Next"), ("link", "Catalogue")]
    return capture_of(
        screen(0, "http://site.test/", controls=controls, title="Catalogue"),
        recorded_action(1, "http://site.test/", role="button", name="Next"),
        screen(2, "http://site.test/index.html", controls=controls, title="Catalogue"),
        recorded_action(3, "http://site.test/index.html", role="link", name="Catalogue"),
    )


def test_the_request_names_every_recorded_key_of_one_screen() -> None:
    """What the failing request left the model to work out for itself."""
    segments = observation_segments(folded_capture())
    evidence = SourceEvidence.from_segments(segments)
    by_id = {segment.segment_id: segment for segment in segments}

    prompt = build_screen_actions_prompt(
        FlowPromptContext(project_name="Folded"),
        screen_id="catalogue",
        screen_name="Catalogue",
        elements=[("next", "Next")],
        interactions=[by_id[s] for s in evidence.interactions_by_screen()["home"]],
        recorded_keys=evidence.recorded_keys["home"],
    )

    assert "RECORDED AS" in prompt.user
    assert 'recorded under 2 keys: "home", "index.html"' in prompt.user
    assert "do not let it change any confidence" in prompt.user
    # The segments that caused the reconciliation are still shown verbatim.
    assert 'On screen "index.html"' in prompt.user


def test_a_screen_with_one_recorded_key_says_nothing_about_folding() -> None:
    """No noise where there is no discrepancy."""
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/cart.html", controls=[("button", "Pay")]),
            recorded_action(1, "http://site.test/cart.html", role="button", name="Pay"),
        )
    )
    evidence = SourceEvidence.from_segments(segments)

    prompt = build_screen_actions_prompt(
        FlowPromptContext(project_name="One key"),
        screen_id="cart",
        screen_name="Cart",
        elements=[("pay", "Pay")],
        interactions=segments[1:2],
        recorded_keys=evidence.recorded_keys["cart.html"],
    )

    assert "RECORDED AS" not in prompt.user


def test_the_rule_is_stated_as_a_principle_not_a_list_of_excuses() -> None:
    """Rule 11 named one bad reason and the model found the next one.

    It now says what confidence *is* - a statement about this reference's
    relationship to this segment - and names reconciling the screen among the
    things that are not about the interaction at all.
    """
    collapsed = " ".join(STAGE1B_SYSTEM_PROMPT.split())

    assert "Confidence describes this reference's relationship to the segment it cites" in collapsed
    assert "reconciling the screen it was recorded on with the screen you are" in collapsed
    assert "observation about the screen's identity, not about the interaction" in collapsed
    assert "see RECORDED AS, which lists every key this one screen" in collapsed


# --- 4. through the service --------------------------------------------------


@pytest.fixture
def folded_project(db_session: Session, project_id: uuid.UUID) -> tuple[uuid.UUID, list[str]]:
    return project_id, seed_capture(db_session, project_id, folded_capture())


def service_with(*responses: object, attempts: int = 0) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(
            _env_file=None, flow_staged_generation=True, flow_repair_attempts=attempts
        ),
    )


def test_a_run_whose_actions_arrive_downgraded_now_succeeds(
    db_session: Session, folded_project: tuple[uuid.UUID, list[str]]
) -> None:
    """The reported shape end to end: downgraded on arrival, stored explicit.

    The stage-1b answer marks both interactions `inferred` for the reason the
    live run gave. The run completes, the stored flow cites them explicitly,
    and the run's own summary records both adjustments with the explanation
    they replaced.
    """
    project_id, segment_ids = folded_project
    listing, first_click, second_listing, second_click = segment_ids

    draft = {
        "schema_version": 1,
        "name": "Catalogue",
        "entry_screen_id": "catalogue",
        "source_refs": [ref(listing)],
        "screens": [
            {
                "screen_id": "catalogue",
                "name": "Catalogue",
                # The screen's own claim may be inferred: naming one screen
                # from two recorded keys is an inference about the screen.
                "source_refs": [
                    ref(listing, "inferred", 'Served at "/" and "/index.html".'),
                    ref(second_listing),
                ],
                "elements": [
                    {
                        "element_id": "next",
                        "label": "Next",
                        "element_type": "button",
                        "source_refs": [ref(listing)],
                    },
                    {
                        "element_id": "catalogue_link",
                        "label": "Catalogue",
                        "element_type": "link",
                        "source_refs": [ref(listing)],
                    },
                ],
                "actions": [],
            }
        ],
    }
    actions = {
        "actions": [
            {
                "action_id": "click-next",
                "description": "The user clicks Next",
                "element_id": "next",
                "source_refs": [ref(first_click)],
            },
            {
                "action_id": "open-catalogue",
                "description": "The user opens the catalogue",
                "element_id": "catalogue_link",
                "source_refs": [
                    ref(second_click, "inferred", SCREEN_IDENTITY_REASON),
                ],
            },
        ]
    }
    service = service_with(draft, actions, {"navigation": []})

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.status.value == "succeeded"
    versions = versions_of(db_session, project_id)
    assert len(versions) == 1

    screen_claim = versions[0].artifact["screens"][0]
    cited = {
        reference["segment_id"]: reference
        for action in screen_claim["actions"]
        for reference in action["source_refs"]
    }
    assert set(cited) == {first_click, second_click}, "every citation survives"
    for reference in cited.values():
        assert reference["confidence"] == "explicit"
        assert reference.get("inference_reason") is None

    # The screen's own inference about its identity is untouched.
    assert screen_claim["source_refs"][0]["confidence"] == "inferred"
    assert screen_claim["source_refs"][0]["inference_reason"] == (
        'Served at "/" and "/index.html".'
    )

    grounded = service.provider.calls  # type: ignore[attr-defined]
    assert [call.purpose for call in grounded] == [
        "flow_reconstruction_stage1",
        "flow_reconstruction_stage1_actions",
        "flow_reconstruction_stage2",
    ], "no extra call was spent on this"


def test_the_run_reports_what_the_evidence_settled(
    db_session: Session, folded_project: tuple[uuid.UUID, list[str]]
) -> None:
    """Not a silent rewrite: the run says which reference it changed.

    `processing_runs.input_summary` carries the action, the segment and the
    explanation that was dropped, so a reader can see that a provenance value
    came from the evidence rather than from the model.
    """
    from app.models import ProcessingRun

    project_id, segment_ids = folded_project
    listing, first_click, second_listing, second_click = segment_ids
    draft = {
        "schema_version": 1,
        "name": "Catalogue",
        "entry_screen_id": "catalogue",
        "source_refs": [ref(listing)],
        "screens": [
            {
                "screen_id": "catalogue",
                "name": "Catalogue",
                "source_refs": [ref(listing), ref(second_listing)],
                "elements": [
                    {
                        "element_id": element_id,
                        "label": element_id,
                        "element_type": "button",
                        "source_refs": [ref(listing)],
                    }
                    for element_id in ("next", "catalogue_link")
                ],
                "actions": [],
            }
        ],
    }
    actions = {
        "actions": [
            {
                "action_id": "click-next",
                "description": "The user clicks Next",
                "element_id": "next",
                "source_refs": [ref(first_click, "inferred", SCREEN_IDENTITY_REASON)],
            },
            {
                "action_id": "open-catalogue",
                "description": "The user opens the catalogue",
                "element_id": "catalogue_link",
                "source_refs": [ref(second_click)],
            },
        ]
    }

    response = service_with(draft, actions, {"navigation": []}).reconstruct(
        db_session, project_id=project_id
    )

    run = db_session.get(ProcessingRun, response.processing_run_id)
    reported = run.input_summary["interaction_confidence_grounded"]

    assert reported == [
        {
            "action_id": "click-next",
            "segment_id": first_click,
            "dropped_inference_reason": SCREEN_IDENTITY_REASON,
        }
    ]


def test_a_run_whose_actions_cite_the_wrong_segment_still_fails(
    db_session: Session, folded_project: tuple[uuid.UUID, list[str]]
) -> None:
    """Grounding is not a way past the gates it runs before.

    The answer cites the screen listing instead of the recorded interactions.
    Nothing is settled - the listing records no interaction - and the run is
    refused for the evidence it left unrepresented, exactly as before.
    """
    project_id, segment_ids = folded_project
    listing, _, second_listing, _ = segment_ids
    draft = {
        "schema_version": 1,
        "name": "Catalogue",
        "entry_screen_id": "catalogue",
        "source_refs": [ref(listing)],
        "screens": [
            {
                "screen_id": "catalogue",
                "name": "Catalogue",
                "source_refs": [ref(listing), ref(second_listing)],
                "elements": [
                    {
                        "element_id": element_id,
                        "label": element_id,
                        "element_type": "button",
                        "source_refs": [ref(listing)],
                    }
                    for element_id in ("next", "catalogue_link")
                ],
                "actions": [],
            }
        ],
    }
    actions = {
        "actions": [
            {
                "action_id": "browse",
                "description": "The user browses",
                "element_id": "next",
                "source_refs": [ref(listing)],
            }
        ]
    }

    with pytest.raises(CompletenessError) as exc:
        service_with(draft, actions).reconstruct(db_session, project_id=project_id)

    assert exc.value.details["problem_kinds"] == {"unrepresented_action": 2}
    assert versions_of(db_session, project_id) == []
