"""What a contract re-checks when it is handed an existing model instance.

The reported defect was that a `Screen` mutated by `model_copy` could enter
`FlowDraft` unvalidated. Measured against the installed pydantic (2.13.5) that
turned out to be only half right, and the half that was wrong matters as much
as the half that was right — so both are pinned here rather than described.

**Model validators already re-ran.** A `model_validator(mode="after")` on a
nested model fires when the instance is placed into a containing contract, so
`Screen._check_internal_references` and `Flow._check_references` were never
bypassed, and `model_construct` was caught by the same mechanism.

**Field constraints did not.** `Element(...).model_copy(update={"label": ""})`
produces an element whose `label` is empty against a `NonEmptyStr` annotation,
and placing it in a `Screen` and then a `FlowDraft` accepted it at every step:
`model_copy` writes straight into `__dict__`, and a nested instance of the
exact annotated class was taken on trust. An empty label could therefore reach
a persisted artifact.

`ContractModel` now sets `revalidate_instances="always"`, which closes that.
Verified rather than assumed: the config has to sit on the model being
revalidated, setting it on a container had no effect, and
`"subclass-instances"` does not help because the instances are of the exact
annotated class.

**What no config can close**, and so remains a call-site obligation: a
`model_copy` on the *container* never validates at all. The established answer
in this codebase is to re-parse the dump, which `app.flow.staged.with_actions`,
`app.flow.transcript` and `app.flow.document.merge_document_drafts` all do.

Pure: no database, no provider, no network.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from app.flow.staged import FlowDraft
from app.schemas.common import ContractModel
from app.schemas.flow import (
    Action,
    Element,
    Flow,
    NavigationEdge,
    Rule,
    Screen,
)

REF: list[dict[str, str]] = [{"segment_id": "seg_aaaaaa_0001", "confidence": "explicit"}]


def element(element_id: str = "el_a", **overrides: Any) -> Element:
    return Element.model_validate(
        {
            "element_id": element_id,
            "label": "Quantity",
            "element_type": "field",
            "source_refs": REF,
            **overrides,
        }
    )


def action(action_id: str = "act_a", element_id: str | None = "el_a") -> Action:
    return Action.model_validate(
        {
            "action_id": action_id,
            "description": "Update the quantity",
            "element_id": element_id,
            "source_refs": REF,
        }
    )


def screen(screen_id: str = "scr_a", **overrides: Any) -> Screen:
    base: dict[str, Any] = {
        "screen_id": screen_id,
        "name": "Cart",
        "elements": [element()],
        "actions": [action()],
        "source_refs": REF,
    }
    return Screen.model_validate({**base, **overrides})


def draft(screens: list[Screen], **overrides: Any) -> FlowDraft:
    return FlowDraft(name="Spec", screens=screens, source_refs=REF, **overrides)


# --- the configuration itself ---------------------------------------------------


def test_the_base_contract_revalidates_instances() -> None:
    """One place, inherited by every contract, rather than per-model opt-in."""
    assert ContractModel.model_config["revalidate_instances"] == "always"
    assert ContractModel.model_config["extra"] == "forbid"
    for model in (Element, Action, Screen, Rule, NavigationEdge, Flow, FlowDraft):
        assert model.model_config["revalidate_instances"] == "always", model.__name__


# --- the defect: a field constraint on a copied nested instance -----------------


def test_a_copied_element_with_an_empty_label_cannot_enter_a_screen() -> None:
    """The actual bypass, through the pathway it was reported on."""
    invalid = element().model_copy(update={"label": ""})
    assert invalid.label == "", "model_copy itself still validates nothing"

    with pytest.raises(ValidationError, match="label"):
        screen(elements=[invalid])


def test_a_copied_screen_with_an_empty_name_cannot_enter_a_draft_or_flow() -> None:
    """The same class of defect one level up, at both remaining boundaries."""
    invalid = screen().model_copy(update={"name": ""})

    with pytest.raises(ValidationError, match="name"):
        draft([invalid])
    with pytest.raises(ValidationError, match="name"):
        Flow(name="Spec", screens=[invalid], source_refs=REF)


def test_a_copied_element_with_a_malformed_identifier_is_refused() -> None:
    """`Identifier` is a pattern, and a pattern is a field constraint too."""
    invalid = element().model_copy(update={"element_id": "not a valid id!"})

    with pytest.raises(ValidationError, match="element_id"):
        screen(elements=[invalid], actions=[])


# --- what already worked, and must keep working ---------------------------------


def test_a_copy_that_dangles_an_internal_reference_is_refused() -> None:
    """A model validator, which re-ran before this change and still does."""
    orphaned = screen().model_copy(update={"elements": []})

    with pytest.raises(ValidationError, match="does not match any element"):
        draft([orphaned])


def test_duplicate_identifiers_are_refused() -> None:
    with pytest.raises(ValidationError, match="duplicate element_id"):
        screen(elements=[element(), element()], actions=[])
    with pytest.raises(ValidationError, match="duplicate screen_id"):
        Flow(name="Spec", screens=[screen(), screen()], source_refs=REF)


def test_a_dangling_navigation_endpoint_is_refused() -> None:
    edge = NavigationEdge.model_validate(
        {
            "from_screen_id": "scr_a",
            "to_screen_id": "scr_missing",
            "action_id": None,
            "source_refs": REF,
        }
    )
    with pytest.raises(ValidationError, match="to_screen_id"):
        Flow(name="Spec", screens=[screen()], navigation=[edge], source_refs=REF)


def test_an_edge_citing_an_action_of_another_screen_is_refused() -> None:
    edge = NavigationEdge.model_validate(
        {
            "from_screen_id": "scr_a",
            "to_screen_id": "scr_b",
            "action_id": "act_elsewhere",
            "source_refs": REF,
        }
    )
    with pytest.raises(ValidationError, match="action_id"):
        Flow(
            name="Spec",
            screens=[screen("scr_a"), screen("scr_b")],
            navigation=[edge],
            source_refs=REF,
        )


def test_a_model_constructed_instance_is_still_caught() -> None:
    """`model_construct` skips everything; the container is the net."""
    smuggled = Screen.model_construct(
        screen_id="scr_a",
        name="Cart",
        description=None,
        elements=[],
        actions=[action()],
        rules=[],
        source_refs=[],
    )
    with pytest.raises(ValidationError):
        draft([smuggled])


# --- valid models are unaffected ------------------------------------------------


def test_a_valid_instance_passes_through_every_boundary() -> None:
    built = draft([screen()])
    flow = built.to_flow()
    assert flow.screens[0].elements[0].label == "Quantity"
    assert Flow.model_validate(flow.model_dump()).name == flow.name


def test_optional_fields_may_be_omitted() -> None:
    bare = Screen.model_validate({"screen_id": "scr_bare", "name": "Mentioned", "source_refs": REF})
    assert bare.description is None
    assert bare.elements == [] and bare.actions == [] and bare.rules == []
    assert draft([bare]).screens[0].screen_id == "scr_bare"


def test_a_benign_model_copy_still_produces_a_usable_instance() -> None:
    """The copy pathway is not forbidden, only no longer trusted blindly."""
    renamed = screen().model_copy(update={"name": "Shopping cart"})
    assert draft([renamed]).screens[0].name == "Shopping cart"


def test_branches_loops_multiple_entries_and_terminals_are_accepted() -> None:
    """The shapes a naive graph rule would wrongly reject, still valid.

    A branch out of one screen, a loop back to it, a second screen with no
    inbound edge, and a terminal with no outbound edge.
    """
    a, b, c, d = (screen(f"scr_{k}") for k in "abcd")

    def edge(source: str, target: str, act: str | None = "act_a") -> NavigationEdge:
        return NavigationEdge.model_validate(
            {
                "from_screen_id": source,
                "to_screen_id": target,
                "action_id": act,
                "source_refs": REF,
            }
        )

    flow = Flow(
        name="Branching",
        entry_screen_id="scr_a",
        screens=[a, b, c, d],
        navigation=[
            edge("scr_a", "scr_b"),  # branch one
            edge("scr_a", "scr_d"),  # branch two
            edge("scr_b", "scr_a"),  # a loop
            edge("scr_c", "scr_d"),  # a second, unreferenced entry point
        ],
        source_refs=REF,
    )

    assert len(flow.navigation) == 4
    assert Flow.model_validate(flow.model_dump()).navigation == flow.navigation


# --- the limit a config cannot reach --------------------------------------------


def test_model_copy_on_a_container_still_validates_nothing() -> None:
    """Documented, not fixed by configuration — and the established answer.

    `model_copy` never runs validators on the model it copies, so a container
    copied with an invalid update is invalid in hand. No value of
    `revalidate_instances` changes that, because nothing is being validated at
    all. Re-parsing the dump is what callers do, and it catches it.
    """
    flow = Flow(name="Spec", screens=[screen()], source_refs=REF)
    broken = flow.model_copy(
        update={
            "navigation": [
                NavigationEdge.model_validate(
                    {
                        "from_screen_id": "scr_a",
                        "to_screen_id": "scr_missing",
                        "action_id": None,
                        "source_refs": REF,
                    }
                )
            ]
        }
    )

    assert broken.navigation[0].to_screen_id == "scr_missing", "no validation ran"
    with pytest.raises(ValidationError, match="to_screen_id"):
        Flow.model_validate(broken.model_dump())


def test_revalidation_does_not_mutate_the_instance_it_was_given() -> None:
    """An approved artifact handed to a new container is left alone.

    Revalidation copies rather than adopts, so building something from an
    existing flow's screens cannot reach back and change that flow — which is
    what matters when the flow in hand is a persisted, approved version.
    """
    approved = Flow(name="Approved", screens=[screen()], source_refs=REF)
    before = approved.model_dump()

    rebuilt = draft(list(approved.screens))
    rebuilt.screens[0].elements[0].label = "Edited in the copy"

    assert approved.model_dump() == before, "the approved artifact is untouched"
    assert approved.screens[0].elements[0].label == "Quantity"
