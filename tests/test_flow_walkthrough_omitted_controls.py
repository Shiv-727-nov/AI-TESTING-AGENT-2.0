"""The reported regression: a reconstruction that omits observed controls.

A live DemoBlaze walkthrough of 24 observations was refused with twelve
recorded controls unrepresented - `Place Order` on the cart, `Next` and
`Previous` on the home page, `Close` / `Log in` / `Send message` / `Sign up` /
`Toggle navigation` and four text fields on the product page - and
`0 element(s) cite its evidence` for every one of them. The run left no
`processing_runs` row and no `llm_calls` row behind, because the whole
transaction rolled back; the debug capture it wrote first is the only record of
what the model answered, and it answered with three screens whose `elements`
and `actions` lists were both empty.

`tests/fixtures/walkthrough_omitted_controls/` holds both halves of that run,
exported read-only, so the defect reproduces here with no provider and no
browser. What the evidence showed:

* the capture really does record all twelve controls, on three screens, with
  the segment IDs that evidence each one;
* the stage-1 checklist named every one of them and was not truncated;
* **the checklist named the controls without naming those segment IDs**, while
  `check_control_coverage` identifies a control *only* by citation - so an
  element could satisfy the prose and still represent nothing;
* **nothing obliged the answer to contain elements at all.** The per-screen
  element count lived in prose and in the completeness gate. An empty list was
  schema-valid output, and at `FLOW_REPAIR_ATTEMPTS=0` the first answer was
  the only answer.

So the fix is in three places and this module tests all three: the checklist
carries each control's segments, the stage-1 contract refuses a screen short of
its recorded controls, and a control must be represented on the screen it was
observed on. The diagnostics name the control, the screen and the segments
throughout, and a repair may not drop what an earlier attempt represented.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import CompletenessError, LLMError
from app.flow.completeness import (
    SourceEvidence,
    check_control_coverage,
    check_control_regression,
    represented_controls,
    validate_completeness,
)
from app.flow.prompt import build_stage1_prompt, render_observed_screens
from app.flow.service import FlowReconstructionService
from app.flow.staged import FlowDraft, ScreenRequirement, build_stage1_model
from app.schemas.flow import Screen
from app.schemas.source import SourceSegment
from tests.fakes import FakeProvider
from tests.test_flow_service import versions_of
from tests.test_flow_walkthrough_screen_identity import (
    action,
    capture_of,
    observation_segments,
    screen,
    seed_capture,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "walkthrough_omitted_controls"

#: Every control the reported run was refused for, as the error listed them.
#: Twelve, which is also every control the capture records - the run
#: represented none of them.
REPORTED = {
    ("cart.html", "button", "Place Order"),
    ("home", "button", "Next"),
    ("home", "button", "Previous"),
    ("prod.html", "button", "Close"),
    ("prod.html", "button", "Log in"),
    ("prod.html", "button", "Send message"),
    ("prod.html", "button", "Sign up"),
    ("prod.html", "button", "Toggle navigation"),
    ("prod.html", "textbox", "Contact Email:"),
    ("prod.html", "textbox", "Message:"),
    ("prod.html", "textbox", "Password:"),
    ("prod.html", "textbox", "Username:"),
}


def reported_segments() -> list[SourceSegment]:
    """The failing project's persisted catalogue, as the service loads it."""
    return [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]


def reported_answer() -> dict[str, Any]:
    """The stage-1 response that run actually produced."""
    return json.loads((FIXTURES / "rejected_stage1.json").read_text(encoding="utf-8"))


def requirements_for(evidence: SourceEvidence) -> list[ScreenRequirement]:
    return [ScreenRequirement(*entry) for entry in evidence.screen_requirements()]


def keys_of(evidence: SourceEvidence) -> list[str]:
    return [requirement.screen_key for requirement in requirements_for(evidence)]


def ref(segment_id: str) -> dict[str, str]:
    return {"segment_id": segment_id, "confidence": "explicit"}


def element(element_id: str, label: str, *segment_ids: str, role: str = "button") -> dict:
    return {
        "element_id": element_id,
        "label": label,
        "element_type": role,
        "source_refs": [ref(segment_id) for segment_id in segment_ids],
    }


def screens_of(*screens: tuple[str, str, list[dict]]) -> list[Screen]:
    """`(screen_id, a segment it cites, its elements)` as validated screens."""
    return [
        Screen.model_validate(
            {
                "screen_id": screen_id,
                "name": screen_id,
                "source_refs": [ref(segment_id)],
                "elements": elements,
            }
        )
        for screen_id, segment_id, elements in screens
    ]


# --- 1. the reported run, reproduced from its own record -----------------------


def test_the_capture_records_every_control_the_run_was_refused_for() -> None:
    """Step one of the trace: the omissions were real observations.

    Twelve distinct controls on three screens - the fourth recorded screen key,
    `index.html`, is the home page's default document and folds into it - and
    every one of them is in the error the UI showed.
    """
    evidence = SourceEvidence.from_segments(reported_segments())

    observed = {
        (identity.screen_key, identity.role, identity.name) for identity in evidence.controls
    }
    assert observed == REPORTED
    assert keys_of(evidence) == ["home", "prod.html", "cart.html"]
    assert [r.min_elements for r in requirements_for(evidence)] == [2, 9, 1]
    # Each one carries the segments that evidence it: a screen observation that
    # listed it, and any interaction that targeted it.
    for control in evidence.controls_by_screen()["prod.html"]:
        assert "seg_147cb9_0007" in control.segment_ids, control.label()


def test_the_recorded_answer_reproduces_the_failure_offline() -> None:
    """Step two: the same twelve problems, from the model's own response.

    The response is the stage-1 answer the failing run produced, and this is
    the error the UI reported - including the part that identifies the cause,
    `0 element(s)`, on every control at once.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    draft = FlowDraft.model_validate(reported_answer())

    problems = check_control_coverage(draft.screens, evidence, screen_keys=keys_of(evidence))

    assert len(problems) == 12
    assert {(problem.screen_key, problem.detail.split("'")[1]) for problem in problems} == {
        (screen_key, name) for screen_key, _, name in REPORTED
    }
    assert all("no element cites any of the segments" in p.detail for p in problems)
    # Every screen the model returned cites real evidence, so this is not a
    # citation failure: the screens are there and the elements are not.
    assert [len(screen.elements) for screen in draft.screens] == [0, 0, 0]


def test_the_recorded_answer_is_now_refused_as_stage_one_output() -> None:
    """The fix at the layer the answer was produced for.

    An empty `elements` list on a screen that recorded nine controls is no
    longer a valid stage-1 response. The failure names each short screen and
    both numbers, which is a repairable output error rather than twelve
    identical completeness problems.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    narrowed = build_stage1_model(requirements_for(evidence))

    with pytest.raises(ValidationError) as exc:
        narrowed.model_validate(reported_answer())

    message = str(exc.value)
    for screen_key, declared, required in (
        ("home", 0, 2),
        ("prod.html", 0, 9),
        ("cart.html", 0, 1),
    ):
        assert f"observed as {screen_key!r}) declares {declared} element(s)" in message
        assert f"{required} control(s) were recorded on that screen" in message


def test_the_faithful_answer_to_the_same_capture_passes_every_gate() -> None:
    """The control case: the answer the fixed request asks for is accepted.

    One element per checklist entry, each citing a segment the checklist
    offered. Nothing here is a selector, a URL or an invented control - only
    the twelve the capture recorded.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    answer = reported_answer()
    for index, screen_data in enumerate(answer["screens"]):
        screen_key = keys_of(evidence)[index]
        screen_data["elements"] = [
            element(
                f"control-{position}",
                control.identity.name,
                control.segment_ids[0],
                role="text_input" if control.identity.role == "textbox" else "button",
            )
            for position, control in enumerate(evidence.controls_by_screen()[screen_key])
        ]

    narrowed = build_stage1_model(requirements_for(evidence))
    draft = FlowDraft.model_validate(narrowed.model_validate(answer).model_dump())

    assert check_control_coverage(draft.screens, evidence, screen_keys=keys_of(evidence)) == []
    assert len(represented_controls(draft.screens, evidence)) == 12


# --- 2. the checklist and the guard name the same things ----------------------


def test_the_checklist_offers_exactly_the_citations_the_guard_accepts() -> None:
    """The drift that made the prompt unanswerable in practice.

    The guard represents a control by an element citing one of *its* evidencing
    segments. So every ID the checklist offers must be one of those, and every
    control the guard demands must appear in the checklist - otherwise a model
    that followed the prompt exactly can still be refused, which is what
    happened.
    """
    evidence = SourceEvidence.from_segments(reported_segments())

    listed = evidence.controls_by_screen()
    assert {
        (screen_key, control.identity.role, control.identity.name)
        for screen_key, controls in listed.items()
        for control in controls
    } == REPORTED

    for screen_key, controls in listed.items():
        for control in controls:
            assert set(control.segment_ids) == evidence.controls[control.identity]
            assert control.identity.screen_key == screen_key


@pytest.mark.parametrize("position", [1, 2])
def test_an_interaction_segment_identifies_the_control_it_targeted(position: int) -> None:
    """An offered citation that belongs to one control identifies that one.

    `Contact Email:` on the product page was observed three times: in the
    screen listing, and twice as the target of an interaction. The two
    interaction segments evidence nothing else, so a single element citing
    either one represents this control and no other - whichever of them the
    model picks from the checklist.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    control = next(
        entry
        for entry in evidence.controls_by_screen()["prod.html"]
        if entry.identity.name == "Contact Email:"
    )
    assert control.segment_ids == (
        "seg_147cb9_0007",
        "seg_147cb9_0014",
        "seg_147cb9_0015",
    )

    screens = screens_of(
        ("home", "seg_147cb9_0000", []),
        (
            "prod_detail",
            "seg_147cb9_0007",
            [element("email", "Contact Email:", control.segment_ids[position])],
        ),
        ("cart", "seg_147cb9_0023", []),
    )

    represented = represented_controls(screens, evidence, screen_keys=keys_of(evidence))
    assert represented == {control.identity}, "that control, and only it"


def test_the_shared_screen_listing_represents_one_control_per_element() -> None:
    """Why the checklist has to be answered entry by entry.

    Nine of the product page's controls are evidenced only by the one screen
    observation that listed them. That segment is a valid citation for any of
    the nine, so nine elements citing it represent nine controls and three
    elements citing it represent three - the maximum matching is what keeps one
    element from standing in for all of them.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    listing = "seg_147cb9_0007"

    for declared in (1, 3, 9):
        screens = screens_of(
            ("home", "seg_147cb9_0000", []),
            (
                "prod_detail",
                listing,
                [element(f"e{index}", f"Control {index}", listing) for index in range(declared)],
            ),
            ("cart", "seg_147cb9_0023", []),
        )
        represented = represented_controls(screens, evidence, screen_keys=keys_of(evidence))
        assert len(represented) == declared, declared
        assert all(identity.screen_key == "prod.html" for identity in represented)


def test_a_repeated_observation_is_one_control_with_the_union_of_its_evidence() -> None:
    """A page visited twice records its controls twice and owes one element.

    The two visits' segment IDs are unioned rather than one of them winning, so
    an element citing either visit represents the control - and the checklist
    says so by naming both.
    """
    controls = [("button", "Next"), ("button", "Previous")]
    evidence = SourceEvidence.from_segments(
        observation_segments(
            capture_of(
                screen(0, "http://site.test/shop/", controls=controls),
                action(1, "http://site.test/shop/", role="button", name="Next"),
                screen(2, "http://site.test/shop/index.html", controls=controls),
            )
        )
    )

    listed = evidence.controls_by_screen()["shop"]

    assert [control.label() for control in listed] == ['button "Next"', 'button "Previous"']
    next_button = listed[0]
    assert len(next_button.segment_ids) == 3, "two listings and the interaction"
    previous_button = listed[1]
    assert len(previous_button.segment_ids) == 2, "two listings, never interacted with"
    # Either visit's segment represents it; the demand is still one element.
    for segment_id in next_button.segment_ids:
        screens = screens_of(("shop", segment_id, [element("next", "Next", segment_id)]))
        assert next_button.identity in represented_controls(screens, evidence)


def test_a_large_control_inventory_is_rendered_whole() -> None:
    """No truncation, no elision, no cap: 150 controls produce 150 entries.

    The checklist is the closed list the guard scores against, so a renderer
    that shortened it would reintroduce exactly the guessing it removes. Each
    entry still carries its citation, and the segment catalogue's own cap is
    untouched - it bounds segments, not controls.
    """
    controls = [("textbox", f"Field {index}:") for index in range(150)]
    segments = observation_segments(
        capture_of(screen(0, "http://site.test/form.html", controls=controls))
    )
    evidence = SourceEvidence.from_segments(segments)

    rendered = render_observed_screens(
        evidence.screen_requirements(),
        evidence.interactions_by_screen(),
        evidence.controls_by_screen(),
    )

    assert "150 control(s) recorded on this screen" in rendered
    for index in range(150):
        assert f'textbox "Field {index}:" — cite ' in rendered
    assert rendered.count(" — cite ") == 150
    assert "..." not in rendered and "and others" not in rendered

    # And through the real prompt builder, which is where a cap would live.
    prompt = build_stage1_prompt(
        _context(),
        segments,
        observed_screens=evidence.screen_requirements(),
        observed_interactions=evidence.interactions_by_screen(),
        observed_controls=evidence.controls_by_screen(),
    )
    for index in range(150):
        assert f'textbox "Field {index}:"' in prompt.user


def _context() -> Any:
    from app.flow.prompt import FlowPromptContext

    return FlowPromptContext(project_name="Large inventory")


# --- 3. the same control on two screens is two controls -----------------------


def two_screen_evidence() -> SourceEvidence:
    """`Close` on two screens, each observed in its own segment."""
    return SourceEvidence.from_segments(
        observation_segments(
            capture_of(
                screen(0, "http://site.test/cart.html", controls=[("button", "Close")]),
                action(1, "http://site.test/cart.html", role="button", name="Close"),
                screen(2, "http://site.test/checkout.html", controls=[("button", "Close")]),
                action(3, "http://site.test/checkout.html", role="button", name="Close"),
            )
        )
    )


def test_one_label_on_two_screens_needs_an_element_on_each() -> None:
    """Two controls, two demands - never one element standing for both."""
    evidence = two_screen_evidence()
    cart = evidence.controls_by_screen()["cart.html"][0]

    screens = screens_of(
        ("cart", cart.segment_ids[0], [element("close", "Close", cart.segment_ids[0])]),
        ("checkout", "seg_cap001_0002", []),
    )

    problems = check_control_coverage(screens, evidence, screen_keys=["cart.html", "checkout.html"])

    assert len(problems) == 1
    assert problems[0].screen_key == "checkout.html"
    assert "'Close'" in problems[0].detail


def test_an_element_on_the_wrong_screen_does_not_represent_the_control() -> None:
    """Screen identity, kept consistent from observation through validation.

    The element cites the checkout screen's own observation, so its citation is
    real - but it is declared on the cart screen. The checkout control is still
    unrepresented, and the diagnostic says which screen the control belongs to
    rather than reporting a missing citation that is not missing.
    """
    evidence = two_screen_evidence()
    checkout = evidence.controls_by_screen()["checkout.html"][0]

    screens = screens_of(
        ("cart", "seg_cap001_0000", [element("close", "Close", checkout.segment_ids[0])]),
        ("checkout", "seg_cap001_0002", []),
    )
    keys = ["cart.html", "checkout.html"]

    problems = check_control_coverage(screens, evidence, screen_keys=keys)

    assert [problem.screen_key for problem in problems] == ["cart.html", "checkout.html"]
    wrong_screen = next(p for p in problems if p.screen_key == "checkout.html")
    assert "none of them is on the screen observed as 'checkout.html'" in wrong_screen.detail
    assert checkout.segment_ids[0] in wrong_screen.segment_ids


def test_without_the_alignment_the_rule_is_what_it_always_was() -> None:
    """Callers that cannot know which screen is which are not made stricter.

    The single-pass path mints its own screen IDs against no positional
    contract, so it passes no alignment and citations alone decide - exactly as
    before this fix.
    """
    evidence = two_screen_evidence()
    checkout = evidence.controls_by_screen()["checkout.html"][0]

    screens = screens_of(
        ("cart", "seg_cap001_0000", [element("close", "Close", checkout.segment_ids[0])]),
        ("checkout", "seg_cap001_0002", []),
    )

    problems = check_control_coverage(screens, evidence)

    assert [problem.screen_key for problem in problems] == ["cart.html"]


# --- 4. citations that are missing or do not evidence the control -------------


def test_an_element_citing_an_unrelated_segment_represents_nothing() -> None:
    """A real segment ID that is not this control's evidence is not a link.

    The product page was observed twice, and only one of the two listings names
    its modal controls. An element citing the other one is traceable and still
    represents no control - which is the hazard the checklist's IDs remove.
    """
    evidence = SourceEvidence.from_segments(reported_segments())

    screens = screens_of(
        ("home", "seg_147cb9_0000", []),
        (
            "prod_detail",
            "seg_147cb9_0010",
            [element(f"e{index}", f"Control {index}", "seg_147cb9_0010") for index in range(9)],
        ),
        ("cart", "seg_147cb9_0023", []),
    )

    problems = check_control_coverage(screens, evidence, screen_keys=keys_of(evidence))

    assert len(problems) == 12
    assert represented_controls(screens, evidence) == set()
    product = [problem for problem in problems if problem.screen_key == "prod.html"]
    assert len(product) == 9
    assert all("seg_147cb9_0007" in problem.segment_ids for problem in product)


def test_an_element_with_no_citation_at_all_represents_nothing() -> None:
    """The element exists, the control is still unrepresented."""
    evidence = two_screen_evidence()

    screens = screens_of(
        (
            "cart",
            "seg_cap001_0000",
            [
                {
                    "element_id": "close",
                    "label": "Close",
                    "element_type": "button",
                    "source_refs": [],
                }
            ],
        ),
        ("checkout", "seg_cap001_0002", []),
    )

    problems = check_control_coverage(screens, evidence, screen_keys=["cart.html", "checkout.html"])

    assert len(problems) == 2
    assert all("no element cites any of the segments" in p.detail for p in problems)


def test_the_diagnostics_name_the_control_the_screen_and_the_segments() -> None:
    """What a reader and a repair round both need, in the stored error.

    The run that failed stored nothing at all - the transaction rolled back -
    so the error that reaches the UI is the whole diagnosis. It names every
    control, the screen it was observed on, and the segments an element would
    have to cite to represent it.
    """
    evidence = SourceEvidence.from_segments(reported_segments())
    draft = FlowDraft.model_validate(reported_answer())

    with pytest.raises(CompletenessError) as exc:
        validate_completeness(
            draft.screens,
            evidence,
            include_navigation=False,
            stage="flow_reconstruction_stage1",
            screen_keys=keys_of(evidence),
        )

    details = exc.value.details
    # The interactions are unrepresented too - the answer declared no actions
    # either - and the controls are the twelve the UI listed.
    assert details["problem_kinds"]["unrepresented_control"] == 12
    assert details["observed_control_count"] == 12
    assert details["stage"] == "flow_reconstruction_stage1"

    controls = [
        problem for problem in details["problems"] if problem["kind"] == "unrepresented_control"
    ]
    assert len(controls) == 12
    for problem in controls:
        assert problem["screen_key"] in {"home", "prod.html", "cart.html"}
        assert problem["segment_ids"], "a control with no segments is not a demand"
        assert "citing one of: seg_147cb9_" in problem["detail"]

    # The prompt-ready lines carry the IDs too: a repair is asked to add a
    # claim citing a particular segment, so the line has to name it.
    lines = exc.value.problems
    assert sum(1 for line in lines if "unrepresented_control" in line) == 12
    assert all("[evidence: seg_147cb9_" in line for line in lines)


# --- 5. a repair may not trade one omission for another ----------------------


def test_a_repair_that_drops_a_represented_control_is_refused() -> None:
    """The guard on the repair round itself.

    The first answer represents `Next`; the second represents `Previous` and
    drops `Next`. Both answers are equally incomplete, and without this the
    second looks like a different failure rather than a lost correction.
    """
    # Each control was also interacted with, so each has a segment of its own
    # that evidences nothing else - without that the two are indistinguishable
    # to a guard that identifies controls by citation, which is correct and
    # would make "which one was dropped" an unanswerable question.
    controls = [("button", "Next"), ("button", "Previous")]
    evidence = SourceEvidence.from_segments(
        observation_segments(
            capture_of(
                screen(0, "http://site.test/", controls=controls),
                action(1, "http://site.test/", role="button", name="Next"),
                action(2, "http://site.test/", role="button", name="Previous"),
            )
        )
    )
    listed = {control.identity.name: control for control in evidence.controls_by_screen()["home"]}
    next_only = "seg_cap001_0001"
    previous_only = "seg_cap001_0002"
    assert next_only in listed["Next"].segment_ids
    assert previous_only in listed["Previous"].segment_ids

    first = screens_of(("home", "seg_cap001_0000", [element("next", "Next", next_only)]))
    second = screens_of(
        ("home", "seg_cap001_0000", [element("previous", "Previous", previous_only)])
    )
    assert represented_controls(first, evidence) == {listed["Next"].identity}
    assert represented_controls(second, evidence) == {listed["Previous"].identity}

    problems = check_control_regression(first, second, evidence, screen_keys=["home"])

    assert len(problems) == 1
    assert problems[0].kind.value == "regressed_control"
    assert "'Next'" in problems[0].detail
    assert "was represented by the previous attempt" in problems[0].detail
    assert problems[0].segment_ids == listed["Next"].segment_ids


def test_a_repair_that_adds_without_dropping_is_accepted() -> None:
    """The intended correction raises nothing: added, not traded."""
    controls = [("button", "Next"), ("button", "Previous")]
    evidence = SourceEvidence.from_segments(
        observation_segments(capture_of(screen(0, "http://site.test/", controls=controls)))
    )
    segment_id = "seg_cap001_0000"

    first = screens_of(("home", segment_id, [element("next", "Next", segment_id)]))
    second = screens_of(
        (
            "home",
            segment_id,
            [
                element("next", "Next", segment_id),
                element("previous", "Previous", segment_id),
            ],
        )
    )

    assert check_control_regression(first, second, evidence, screen_keys=["home"]) == []
    assert check_control_coverage(second, evidence, screen_keys=["home"]) == []


def test_the_first_attempt_has_no_previous_ground_to_lose() -> None:
    """No previous attempt means no regression, however bad the answer is."""
    evidence = two_screen_evidence()

    assert check_control_regression([], [], evidence, screen_keys=["cart.html"]) == []


# --- 6. the service path, with a fake provider -------------------------------


def omitting_capture() -> dict[str, Any]:
    """Two screens, three controls, one interaction each."""
    return capture_of(
        screen(
            0,
            "http://site.test/cart.html",
            controls=[("button", "Place Order"), ("button", "Close")],
        ),
        action(1, "http://site.test/cart.html", role="button", name="Place Order"),
        screen(2, "http://site.test/checkout.html", controls=[("button", "Pay")]),
        action(3, "http://site.test/checkout.html", role="button", name="Pay"),
    )


def draft_for(
    segment_ids: list[str], *, elements_per_screen: tuple[list[dict], list[dict]]
) -> dict:
    """A stage-1 draft over `omitting_capture`, with the given elements."""
    cart, checkout = elements_per_screen
    return {
        "schema_version": 1,
        "name": "Shop",
        "entry_screen_id": "cart",
        "source_refs": [ref(segment_ids[0])],
        "screens": [
            {
                "screen_id": "cart",
                "name": "Cart",
                "source_refs": [ref(segment_ids[0])],
                "elements": cart,
                "actions": [],
            },
            {
                "screen_id": "checkout",
                "name": "Checkout",
                "source_refs": [ref(segment_ids[2])],
                "elements": checkout,
                "actions": [],
            },
        ],
    }


@pytest.fixture
def omitting_project(db_session: Session, project_id: uuid.UUID) -> tuple[uuid.UUID, list[str]]:
    return project_id, seed_capture(db_session, project_id, omitting_capture())


def service_with(*responses: object, attempts: int = 0) -> FlowReconstructionService:
    return FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(
            _env_file=None, flow_staged_generation=True, flow_repair_attempts=attempts
        ),
    )


def test_a_response_omitting_controls_fails_the_run_and_stores_nothing(
    db_session: Session, omitting_project: tuple[uuid.UUID, list[str]]
) -> None:
    """The reported outcome, through the real service: refused, not stored.

    One element on the cart screen where two controls were recorded, and none
    on the checkout screen. At the configured repair budget of zero this is
    terminal - which is honest - and no flow version is written.
    """
    project_id, segment_ids = omitting_project
    service = service_with(
        draft_for(
            segment_ids,
            elements_per_screen=([element("place", "Place Order", segment_ids[0])], []),
        )
    )

    with pytest.raises((LLMError, CompletenessError)):
        service.reconstruct(db_session, project_id=project_id)

    assert versions_of(db_session, project_id) == []


def test_the_run_that_represents_every_control_succeeds(
    db_session: Session, omitting_project: tuple[uuid.UUID, list[str]]
) -> None:
    """The counterpart: the same capture, answered in full, is stored.

    Proof that the stricter contract is satisfiable by a faithful answer rather
    than refusing everything - the failure mode a guard like this can have.
    """
    project_id, segment_ids = omitting_project
    draft = draft_for(
        segment_ids,
        elements_per_screen=(
            [
                element("place", "Place Order", segment_ids[0]),
                element("close", "Close", segment_ids[0]),
            ],
            [element("pay", "Pay", segment_ids[2])],
        ),
    )
    actions = [
        {
            "actions": [
                {
                    "action_id": "place-order",
                    "description": "The user places the order",
                    "element_id": "place",
                    "source_refs": [ref(segment_ids[1])],
                }
            ]
        },
        {
            "actions": [
                {
                    "action_id": "pay",
                    "description": "The user pays",
                    "element_id": "pay",
                    "source_refs": [ref(segment_ids[3])],
                }
            ]
        },
    ]
    service = service_with(draft, *actions, {"navigation": []})

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.status.value == "succeeded"
    assert len(versions_of(db_session, project_id)) == 1


def test_the_stage_one_request_carries_the_checklist_with_its_citations(
    db_session: Session, omitting_project: tuple[uuid.UUID, list[str]]
) -> None:
    """What the model is actually sent, taken from the recorded call.

    The checklist the guard scores against, each entry naming the segment that
    identifies it - and the schema requiring the field the failing run left
    empty.
    """
    project_id, segment_ids = omitting_project
    service = service_with(draft_for(segment_ids, elements_per_screen=([], [])))

    with pytest.raises((LLMError, CompletenessError)):
        service.reconstruct(db_session, project_id=project_id)

    call = service.provider.calls[0]  # type: ignore[attr-defined]
    assert call.purpose == "flow_reconstruction_stage1"
    assert f'button "Place Order" — cite {segment_ids[0]}' in call.prompt
    assert f'button "Close" — cite {segment_ids[0]}' in call.prompt
    assert f'button "Pay" — cite {segment_ids[2]}' in call.prompt
    assert set(call.schema.model_json_schema()["$defs"]["ObservedScreen"]["required"]) == {
        "screen_id",
        "name",
        "elements",
        "actions",
        # Required since a live two-batch run returned a screen carrying 64
        # cited elements and no citation of its own: a defaulted field is
        # absent from `required`, so a constrained decoder may omit it. See
        # `app.flow.staged.ObservedScreen`.
        "source_refs",
    }


def test_a_repair_round_may_not_give_up_ground_the_first_answer_held(
    db_session: Session, omitting_project: tuple[uuid.UUID, list[str]]
) -> None:
    """The guard, through the service, at a repair budget of one.

    The first answer represents `Place Order` and `Pay` and misses `Close`.
    The repair finds `Close` and loses `Pay` - by declaring the checkout
    screen's element against the cart screen's segment - so it has traded one
    omission for another. The run fails with both findings named: the control
    that is still missing, and the fact that it was already represented once.

    The bound is the configured one. Two stage-1 calls happen, not three, and
    nothing is stored.
    """
    project_id, segment_ids = omitting_project
    cart_listing, cart_click, checkout_listing, _ = segment_ids

    first = draft_for(
        segment_ids,
        elements_per_screen=(
            [
                element("place", "Place Order", cart_click),
                element("close", "Close", cart_click),
            ],
            [element("pay", "Pay", checkout_listing)],
        ),
    )
    repaired = draft_for(
        segment_ids,
        elements_per_screen=(
            [
                element("place", "Place Order", cart_listing),
                element("close", "Close", cart_listing),
            ],
            [element("pay", "Pay", cart_listing)],
        ),
    )
    service = service_with(first, repaired, attempts=1)

    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    kinds = exc.value.details["problem_kinds"]
    assert kinds["regressed_control"] == 1, "Pay was represented and then was not"
    assert kinds["unrepresented_control"] == 1
    regressed = next(
        problem
        for problem in exc.value.details["problems"]
        if problem["kind"] == "regressed_control"
    )
    assert "'Pay'" in regressed["detail"]
    assert regressed["screen_key"] == "checkout.html"

    purposes = [call.purpose for call in service.provider.calls]  # type: ignore[attr-defined]
    assert purposes == ["flow_reconstruction_stage1", "flow_reconstruction_stage1_repair"]
    assert versions_of(db_session, project_id) == []
