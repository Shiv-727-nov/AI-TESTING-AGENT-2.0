"""Recorded controls are named to the model, not counted (M3 walkthrough).

The failure this module exists for. A `cart.html` observation listed 26 control
entries - 17 distinct, because a modal's close button was recorded eight times -
and the reconstruction came back with 16 elements. The run was refused for the
one that was missing:

    the control 'Year:' (textbox) on screen 'cart.html' has no element of its
    own; 16 element(s) cite evidence for other controls

Every part of the guard was right. The deduplication, the canonical screen key,
`screen_requirements` and the maximum matching all agreed that 17 recorded
controls need 17 elements. What the *prompt* said was the number alone - "17
control(s) recorded on this screen" - which asks the model to enumerate 17
controls out of the observation text without losing one, while the interactions
on the same screen were given as a closed checklist of segment IDs.

`render_observed_screens`' own docstring records that naming the interaction IDs
rather than counting them is what fixed exactly this class of failure for
actions. `SourceEvidence.controls_by_screen` is that fix for controls, and the
invariant the tests here are written against is:

    the stage-1 index names every control `check_control_coverage` will demand
    an element for, and names each one exactly once.

Written against the invariant rather than against `Year:`, because the
invariant is what makes the next site work. No provider, no browser: captures
are built as dicts, driven through the real `WalkthroughAdapter`, and the
integration cases use `FakeProvider`.
"""

import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import CompletenessError
from app.flow.completeness import SourceEvidence
from app.flow.prompt import render_observed_screens
from app.flow.service import FlowReconstructionService
from app.flow.staged import FlowDraft
from tests.fakes import FakeProvider
from tests.test_flow_service import versions_of
from tests.test_flow_walkthrough_screen_identity import (
    action,
    capture_of,
    observation_segments,
    screen,
    seed_capture,
)

#: Control roles the capture schema accepts. Parameterised because the control
#: that went missing was a textbox: a fix that only named buttons would be a fix
#: for one screenshot.
CONTROL_ROLES = ["textbox", "button", "link", "checkbox", "radio", "combobox", "region"]

#: Labels that are not button words - colons, parentheses, non-Latin scripts -
#: so what is pinned is the evidence and not the vocabulary.
CONTROL_LABELS = [
    "Year:",
    "Month:",
    "Credit card:",
    "E-mail (work)",
    "Αναζήτηση",
    "汽车",
    "Next",
]

#: The reported capture's cart screen, in shape: 24 entries whose eight `Close`
#: buttons belong to the same site-wide modal, and whose 17 distinct controls
#: are the 17 the real run demanded - `Year:` among them.
REPORTED_CART_CONTROLS = [
    ("button", "Close"),
    ("textbox", "Contact Email:"),
    ("textbox", "Message:"),
    ("button", "Close"),
    ("button", "Send message"),
    ("button", "Close"),
    ("textbox", "Username:"),
    ("textbox", "Password:"),
    ("button", "Close"),
    ("button", "Sign up"),
    ("button", "Close"),
    ("textbox", "Total:"),
    ("textbox", "Country:"),
    ("textbox", "City:"),
    ("textbox", "Credit card:"),
    ("textbox", "Month:"),
    ("textbox", "Year:"),
    ("button", "Close"),
    ("button", "Purchase"),
    ("button", "Close"),
    ("button", "Log in"),
    ("button", "Close"),
    ("button", "Toggle navigation"),
    ("button", "Place Order"),
]


def evidence_for(*observations: dict) -> SourceEvidence:
    return SourceEvidence.from_segments(observation_segments(capture_of(*observations)))


def labels_of(evidence: SourceEvidence) -> dict[str, list[str]]:
    """The checklist, as the labels alone.

    `controls_by_screen` carries each control's evidencing segment IDs beside
    its label, because the guard identifies a control by citation and the
    checklist has to say which citation. These assertions are about *which
    controls* are listed, so they read the labels; the IDs have pins of their
    own below.
    """
    return {
        screen_key: [control.label() for control in controls]
        for screen_key, controls in evidence.controls_by_screen().items()
    }


def index_of(evidence: SourceEvidence) -> str:
    """The stage-1 observed-screen index, rendered as the service renders it."""
    return render_observed_screens(
        evidence.screen_requirements(),
        evidence.interactions_by_screen(),
        evidence.controls_by_screen(),
    )


# --- 1. the projection names what the guard demands ---------------------------


@pytest.mark.parametrize("role", CONTROL_ROLES)
@pytest.mark.parametrize("label", CONTROL_LABELS)
def test_every_recorded_control_is_named_in_the_stage1_index(role: str, label: str) -> None:
    """Whatever its role and whatever its label, the control is named."""
    evidence = evidence_for(screen(0, "http://site.test/cart.html", controls=[(role, label)]))

    rendered = index_of(evidence)

    assert f'{role} "{label}"' in rendered
    assert "each of which needs an element of its own" in rendered


def test_the_index_names_exactly_what_check_control_coverage_will_demand() -> None:
    """The invariant that keeps the prompt and the guard from drifting apart.

    If the index ever named fewer controls than the guard requires elements
    for, a model that followed the index exactly would still be refused - which
    is the failure this module exists for.
    """
    controls = [("textbox", f"Field {index}:") for index in range(12)]
    controls += [("button", "Submit"), ("button", "Submit")]
    evidence = evidence_for(screen(0, "http://site.test/form.html", controls=controls))

    named = labels_of(evidence)["form.html"]
    demanded = [key for key in evidence.controls if key.screen_key == "form.html"]
    requirement = next(req for req in evidence.screen_requirements() if req[0] == "form.html")

    assert len(named) == len(demanded) == requirement[1] == 13
    assert sorted(named) == sorted(f'{key.role} "{key.name}"' for key in demanded)

    # And the other half of the demand: every entry offers the segments the
    # guard will accept as representing that control, which is the only way an
    # element can be linked to it.
    for control in evidence.controls_by_screen()["form.html"]:
        assert set(control.segment_ids) == evidence.controls[control.identity]
        assert control.segment_ids, "a control with no evidence is not a demand"


def test_the_reported_cart_screen_names_all_seventeen_controls() -> None:
    """The reported failure at the layer the root cause was in.

    The repeated entries dedupe to 17, the number the prompt states and the
    number the guard demands are the same 17, and `Year:` - the one the model
    dropped when it was given only the count - is named.
    """
    evidence = evidence_for(
        screen(0, "http://site.test/cart.html", controls=REPORTED_CART_CONTROLS)
    )

    listed = labels_of(evidence)["cart.html"]

    assert len(listed) == 17, listed
    assert listed.count('button "Close"') == 1, "eight observations, one control"
    assert 'textbox "Year:"' in listed
    assert [req for req in evidence.screen_requirements() if req[0] == "cart.html"] == [
        ("cart.html", 17, 0)
    ]

    rendered = index_of(evidence)
    assert "17 control(s) recorded on this screen" in rendered
    for control in evidence.controls_by_screen()["cart.html"]:
        assert f"      {control.label()} — cite " in rendered, control.label()


# --- 2. deduplication and screen identity -------------------------------------


def test_the_listing_is_deterministic_and_deduplicated() -> None:
    """The same capture renders the same list, whatever order it arrived in."""
    controls = [
        ("textbox", "Year:"),
        ("button", "Place Order"),
        ("textbox", "Year:"),
        ("textbox", "Month:"),
    ]
    forwards = labels_of(evidence_for(screen(0, "http://site.test/cart.html", controls=controls)))
    backwards = labels_of(
        evidence_for(screen(0, "http://site.test/cart.html", controls=list(reversed(controls))))
    )

    assert forwards == backwards
    assert forwards["cart.html"] == [
        'button "Place Order"',
        'textbox "Month:"',
        'textbox "Year:"',
    ]


def test_a_url_variant_of_one_page_lists_its_controls_once() -> None:
    """The projection reads the canonical key, so the fold is not undone here.

    A directory and its default document are one screen; listing its controls
    twice would hand the model a checklist twice as long as the evidence.
    """
    controls = [("textbox", "Year:"), ("button", "Place Order")]
    evidence = evidence_for(
        screen(0, "http://site.test/shop/", controls=controls),
        screen(1, "http://site.test/shop/index.html", controls=controls),
    )

    listed = evidence.controls_by_screen()

    assert list(listed) == ["shop"]
    assert labels_of(evidence)["shop"] == ['button "Place Order"', 'textbox "Year:"']
    # Both observations stay citable evidence for the one control, which is
    # what the fold promises: nothing is discarded, the IDs are unioned.
    for control in listed["shop"]:
        assert len(control.segment_ids) == 2, control


def test_identical_labels_on_different_screens_are_listed_under_each() -> None:
    """A shared label is two controls when the source puts it on two screens."""
    evidence = evidence_for(
        screen(0, "http://site.test/cart.html", controls=[("button", "Close")]),
        screen(1, "http://site.test/checkout.html", controls=[("button", "Close")]),
    )

    listed = evidence.controls_by_screen()

    assert labels_of(evidence)["cart.html"] == ['button "Close"']
    assert labels_of(evidence)["checkout.html"] == ['button "Close"']
    # Two controls, two demands, and two different segments to cite - which is
    # how the checklist keeps them distinct for the model as well.
    assert listed["cart.html"][0].segment_ids != listed["checkout.html"][0].segment_ids


def test_the_same_label_with_two_roles_is_two_controls() -> None:
    """A date field and a dropdown both labelled `Year:` each owe an element."""
    evidence = evidence_for(
        screen(
            0,
            "http://site.test/cart.html",
            controls=[("textbox", "Year:"), ("combobox", "Year:")],
        )
    )

    assert labels_of(evidence)["cart.html"] == [
        'combobox "Year:"',
        'textbox "Year:"',
    ]


def test_a_control_with_no_recorded_locator_is_still_named() -> None:
    """Role and accessible name are all the recorder reports, and all that is
    needed: the checklist never asks the model for a selector it never saw."""
    capture = capture_of(
        screen(0, "http://site.test/cart.html", controls=[("button", "Place Order")]),
    )
    capture["observations"].append(
        {
            "index": 1,
            "kind": "action",
            "url": "http://site.test/cart.html",
            "screen_key": "cart.html",
            "action": "click",
            "target": {"role": "button", "name": "Place Order"},
        }
    )
    evidence = SourceEvidence.from_segments(observation_segments(capture))

    rendered = index_of(evidence)

    assert 'button "Place Order"' in rendered
    assert "selector" not in rendered


# --- 3. screens with nothing recorded, and the renderer's own contract --------


def test_a_screen_with_no_recorded_controls_demands_none() -> None:
    """No invention: a screen the recorder listed no controls for gets none."""
    evidence = evidence_for(screen(0, "http://site.test/prod.html", controls=[]))

    assert evidence.controls_by_screen() == {}
    assert "needs an element of its own" not in index_of(evidence)


def test_the_index_still_renders_without_the_control_listing() -> None:
    """Backward compatible: the parameter is optional, and omitting it counts.

    The transcript and prose paths share this renderer and have no recorded
    controls to name, so the count-only line must stay reachable.
    """
    evidence = evidence_for(
        screen(0, "http://site.test/cart.html", controls=[("textbox", "Year:")])
    )

    rendered = render_observed_screens(evidence.screen_requirements())

    assert "1 control(s) recorded on this screen" in rendered
    assert 'textbox "Year:"' not in rendered


def test_the_interaction_checklist_is_unchanged_by_the_control_checklist() -> None:
    """The interaction lines are the fix this one was modelled on; both hold."""
    evidence = evidence_for(
        screen(0, "http://site.test/cart.html", controls=[("button", "Place Order")]),
        action(1, "http://site.test/cart.html", role="button", name="Place Order"),
    )

    rendered = index_of(evidence)

    assert 'button "Place Order"' in rendered
    assert "1 interaction(s) recorded on this screen" in rendered
    assert "every one of which must be cited by an action here:" in rendered


# --- 4. integration: the checklist reaches the model, the guard still bites ---


def cart_capture() -> dict[str, Any]:
    """The reported shape, trimmed to three controls and one interaction."""
    return capture_of(
        screen(
            0,
            "http://site.test/cart.html",
            controls=[("textbox", "Year:"), ("textbox", "Month:"), ("button", "Place Order")],
            title="Cart",
        ),
        action(1, "http://site.test/cart.html", role="button", name="Place Order"),
    )


def cart_draft(segment_ids: list[str], *, labels: list[tuple[str, str]]) -> FlowDraft:
    """A stage-1 draft declaring exactly `labels`, citing the real segments."""
    screen_ref = [{"segment_id": segment_ids[0], "confidence": "explicit"}]
    return FlowDraft.model_validate(
        {
            "schema_version": 1,
            "name": "Cart",
            "source_refs": screen_ref,
            "screens": [
                {
                    "screen_id": "cart",
                    "name": "Cart",
                    "source_refs": screen_ref,
                    "elements": [
                        {
                            "element_id": f"e{index}",
                            "label": label,
                            "element_type": role,
                            "source_refs": screen_ref,
                        }
                        for index, (role, label) in enumerate(labels)
                    ],
                    "actions": [],
                }
            ],
        }
    )


def cart_actions(segment_ids: list[str], element_id: str) -> dict[str, Any]:
    return {
        "actions": [
            {
                "action_id": "place-order",
                "description": "Place the order",
                "element_id": element_id,
                "source_refs": [{"segment_id": segment_ids[1], "confidence": "explicit"}],
            }
        ]
    }


def test_the_service_names_the_controls_in_the_stage_one_prompt(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The projection existing is not the fix; the model receiving it is.

    Drives ingestion, staged reconstruction and persistence for real, and
    asserts on the prompt the service actually sent.
    """
    recorded = [("textbox", "Year:"), ("textbox", "Month:"), ("button", "Place Order")]
    segment_ids = seed_capture(db_session, project_id, cart_capture())
    provider = FakeProvider(
        cart_draft(segment_ids, labels=recorded),
        cart_actions(segment_ids, "e2"),
        {"navigation": []},
    )
    service = FlowReconstructionService(
        provider=provider, settings=Settings(_env_file=None, flow_repair_attempts=0)
    )

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.status.value == "succeeded"
    stage1_prompt = provider.calls[0].prompt
    for role, label in recorded:
        assert f'{role} "{label}"' in stage1_prompt, label
    assert len(versions_of(db_session, project_id)) == 1


def test_an_omitted_control_is_still_refused_and_named(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The reported failure in miniature: three recorded, two declared.

    Naming the controls in the prompt must not excuse omitting one, and the
    diagnostic must still say which control and which screen.
    """
    segment_ids = seed_capture(db_session, project_id, cart_capture())
    service = FlowReconstructionService(
        provider=FakeProvider(
            cart_draft(segment_ids, labels=[("textbox", "Month:"), ("button", "Place Order")]),
            cart_actions(segment_ids, "e1"),
            {"navigation": []},
        ),
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )

    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    details = exc.value.to_dict()["details"]
    assert details["problem_kinds"].get("unrepresented_control") == 1
    problem = details["problems"][0]
    assert problem["screen_key"] == "cart.html"
    assert "Year:" in problem["detail"]
    assert versions_of(db_session, project_id) == [], "nothing is persisted"


def test_the_repair_prompt_also_names_the_recorded_controls(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The bounded repair is the second chance, so it needs the checklist too."""
    recorded = [("textbox", "Year:"), ("textbox", "Month:"), ("button", "Place Order")]
    segment_ids = seed_capture(db_session, project_id, cart_capture())
    provider = FakeProvider(
        cart_draft(segment_ids, labels=recorded[1:]),
        cart_draft(segment_ids, labels=recorded),
        cart_actions(segment_ids, "e2"),
        {"navigation": []},
    )
    service = FlowReconstructionService(
        provider=provider, settings=Settings(_env_file=None, flow_repair_attempts=1)
    )

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.status.value == "succeeded"
    repair_prompt = provider.calls[1].prompt
    for role, label in recorded:
        assert f'{role} "{label}"' in repair_prompt, label


def test_the_full_reported_cart_screen_reconstructs_when_every_control_is_declared(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Every recorded entry, end to end: 17 elements is necessary and enough."""
    capture = capture_of(
        screen(0, "http://site.test/cart.html", controls=REPORTED_CART_CONTROLS, title="Cart")
    )
    segment_ids = seed_capture(db_session, project_id, capture)
    distinct = sorted({(role, name) for role, name in REPORTED_CART_CONTROLS})
    provider = FakeProvider(
        cart_draft(segment_ids, labels=distinct),
        {"navigation": []},
    )
    service = FlowReconstructionService(
        provider=provider, settings=Settings(_env_file=None, flow_repair_attempts=0)
    )

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.status.value == "succeeded"
    assert len(distinct) == 17
    assert len(versions_of(db_session, project_id)) == 1
