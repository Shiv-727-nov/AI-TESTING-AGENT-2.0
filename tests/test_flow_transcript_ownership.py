"""An action is triggered by its own screen's control, and only by that.

The failure behind this file, and a correction to the premise it arrived with:

    HTTP 502 llm_error — "provider output did not match the requested schema"
    screens[1] actions[0].element_id = "pay-button"
    does not match any element on screen "checkout-review"

That reads as the model borrowing a sibling screen's element. It is not what
happened. In the captured artifact `pay-button` is an element **of
`checkout-review`** — the only `pay-button` anywhere in the flow, on the very
screen the action was added to. The model added `process-payment` triggered by
that screen's own pay button, which is correct.

What rejected it was the representation stage's own schema. `FlowAdditions`
carries `screens: list[Screen]`, and `Screen._check_internal_references` demands
that an action's `element_id` name an element in *that object's* `elements`
list. The representation prompt asks — correctly — for only what is new, so the
fragment arrived with `elements: []` and an action referencing a control it was
not re-declaring. `merge_additions` would have merged it perfectly; the fragment
never got that far. The schema and the prompt contradicted each other, and the
schema won.

So a patch is now a patch. `ScreenPatch` has no self-consistency rule, because a
delta is not a screen, and ownership is decided where it is decidable: against
the screen being extended. Two defences:

* **Schema.** `build_transcript_additions_model` pins each patch to one existing
  screen and narrows `actions[].element_id` to *that screen's* elements. A
  sibling's control is not expressible, so the thing the error message described
  — and which the model did not actually do — is now impossible.
* **Deterministic.** `patch_ownership_problems` checks every patch action
  against the elements its screen will own after merging (existing plus the ones
  the patch itself adds). It reports; it never remaps a wrong ID to a
  similar-looking control and never nulls one, because either would invent a
  relationship nobody described.

A brand-new screen stays a whole `Screen`, keeping its own self-consistency
rule, which is the right rule there: an action on a screen nothing else knows
about can only mean an element that screen declares.

Domains below are a hospital pharmacy, a bank onboarding flow, a bus depot and
a school portal — with Hinglish and Tamil evidence — because the mechanism reads
IDs and structure, never prose.
"""

import uuid

import pytest
from pydantic import ValidationError

from app.flow.traceability import Origin, check_traceability
from app.flow.transcript import (
    ScreenPatch,
    TranscriptAdditions,
    attribute_screens,
    build_transcript_additions_model,
    merge_additions,
    patch_ownership_problems,
)
from app.schemas.flow import Flow

DOC = uuid.UUID("a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d")


def seg(n: int) -> str:
    return f"seg_{DOC.hex[:6]}_{n:04d}"


def ref(segment_id: str) -> dict:
    return {"segment_id": segment_id, "confidence": "explicit"}


def el(element_id: str, label: str, segment: str) -> dict:
    return {
        "element_id": element_id,
        "label": label,
        "element_type": "button",
        "source_refs": [ref(segment)],
    }


def act(action_id: str, description: str, segment: str, element_id: str | None = None) -> dict:
    return {
        "action_id": action_id,
        "description": description,
        "element_id": element_id,
        "source_refs": [ref(segment)],
    }


def rl(rule_id: str, description: str, segment: str) -> dict:
    return {"rule_id": rule_id, "description": description, "source_refs": [ref(segment)]}


def scr(screen_id: str, name: str, segment: str, **parts) -> dict:
    return {
        "screen_id": screen_id,
        "name": name,
        "elements": parts.get("elements", []),
        "actions": parts.get("actions", []),
        "rules": parts.get("rules", []),
        "source_refs": [ref(segment)],
    }


def make_flow(screens: list[dict], *, rules: list[dict] | None = None) -> Flow:
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "flow",
            "entry_screen_id": screens[0]["screen_id"],
            "screens": screens,
            "navigation": [],
            "rules": rules or [],
            "source_refs": [ref(seg(0))],
        }
    )


def pharmacy() -> Flow:
    """A hospital pharmacy, with a control on each of two screens."""
    return make_flow(
        [
            scr(
                "dispense",
                "Dispense",
                seg(1),
                elements=[el("confirm-btn", "Confirm dispense", seg(1))],
            ),
            scr(
                "stock-count",
                "Stock count",
                seg(2),
                elements=[el("submit-btn", "Submit count", seg(2))],
            ),
        ]
    )


# --- 1. an action on its own screen's element is valid ------------------------


def test_an_action_triggered_by_its_own_screens_element_is_accepted():
    """The exact case the old schema rejected: an existing control, not re-declared."""
    flow = pharmacy()
    model = build_transcript_additions_model(flow)

    additions = model.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "dispense",
                    "elements": [],
                    "actions": [act("do-dispense", "Dispense the item", seg(1), "confirm-btn")],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    assert patch_ownership_problems(flow, additions) == []
    merged = merge_additions(flow, additions)
    screen = next(s for s in merged.screens if s.screen_id == "dispense")
    assert [(a.action_id, a.element_id) for a in screen.actions] == [("do-dispense", "confirm-btn")]


def test_an_action_triggered_by_an_element_the_patch_adds_is_accepted():
    """Element and action added together, which the merged screen will own."""
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "dispense",
                    "elements": [el("recall-btn", "Recall batch", seg(3))],
                    "actions": [act("recall", "Recall a batch", seg(3), "recall-btn")],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    assert patch_ownership_problems(flow, additions) == []
    merged = merge_additions(flow, additions)
    screen = next(s for s in merged.screens if s.screen_id == "dispense")
    assert {e.element_id for e in screen.elements} == {"confirm-btn", "recall-btn"}


def test_a_null_element_id_is_accepted():
    """An action need not be triggered by a control."""
    flow = pharmacy()
    model = build_transcript_additions_model(flow)
    additions = model.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "stock-count",
                    "elements": [],
                    "actions": [act("auto-reconcile", "Reconciles nightly", seg(2), None)],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )
    assert patch_ownership_problems(flow, additions) == []


# --- 2. an action on another screen's element is rejected ---------------------


def test_borrowing_a_sibling_screens_element_is_unrepresentable():
    """The schema cannot say it: `submit-btn` is not in `dispense`'s enum."""
    flow = pharmacy()
    model = build_transcript_additions_model(flow)

    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "rules": [],
                "screen_patches": [
                    {
                        "screen_id": "dispense",
                        "elements": [],
                        # `submit-btn` belongs to `stock-count`.
                        "actions": [act("x", "Borrowed", seg(1), "submit-btn")],
                        "rules": [],
                        "source_refs": [],
                    }
                ],
                "new_screens": [],
            }
        )


def test_the_deterministic_check_also_rejects_a_borrowed_element():
    """Second defence, on the unconstrained container, reported not repaired."""
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "dispense",
                    "elements": [],
                    "actions": [act("x", "Borrowed", seg(1), "submit-btn")],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    problems = patch_ownership_problems(flow, additions)

    assert len(problems) == 1
    assert "submit-btn" in problems[0]
    assert "dispense" in problems[0]
    # Nothing was changed: no remap, no silent null.
    assert additions.screen_patches[0].actions[0].element_id == "submit-btn"


def test_an_element_that_exists_nowhere_is_rejected():
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "dispense",
                    "elements": [],
                    "actions": [act("x", "Invented", seg(1), "ghost-btn")],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    assert len(patch_ownership_problems(flow, additions)) == 1


def test_a_patch_for_a_screen_the_flow_does_not_have_is_rejected():
    """It would escape `Screen`'s self-consistency rule, so it must not travel."""
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "not-a-screen",
                    "elements": [],
                    "actions": [],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    problems = patch_ownership_problems(flow, additions)

    assert len(problems) == 1
    assert "new_screens" in problems[0], "and it says where it belongs"


def test_an_unknown_screen_id_is_unrepresentable_in_the_scoped_schema():
    flow = pharmacy()
    model = build_transcript_additions_model(flow)
    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "rules": [],
                "screen_patches": [
                    {
                        "screen_id": "not-a-screen",
                        "elements": [],
                        "actions": [],
                        "rules": [],
                        "source_refs": [],
                    }
                ],
                "new_screens": [],
            }
        )


# --- 3. similar element names across screens ---------------------------------


def test_identically_named_controls_on_different_screens_cannot_be_crossed():
    """A bank onboarding flow where three screens each have a `submit`.

    The hardest case for a pooled enum and the easiest for a scoped one: every
    screen's `submit` is a different control, and a patch may only use its own.
    """
    flow = make_flow(
        [
            scr("kyc", "KYC", seg(1), elements=[el("submit", "Submit KYC", seg(1))]),
            scr("address", "Address", seg(2), elements=[el("submit", "Submit address", seg(2))]),
            scr(
                "mandate",
                "Mandate",
                seg(3),
                elements=[el("submit", "Submit mandate", seg(3)), el("cancel", "Cancel", seg(3))],
            ),
        ]
    )
    model = build_transcript_additions_model(flow)
    schema = model.model_json_schema()

    actions = {
        name: definition["properties"]["element_id"]
        for name, definition in schema["$defs"].items()
        if name.endswith("_Action")
    }
    # A one-value `Literal` renders as `const`, more than one as `enum`.
    choices = {
        name: (branch["const"],) if "const" in branch else tuple(branch.get("enum", ()))
        for name, prop in actions.items()
        for branch in [prop["anyOf"][0]]
    }
    # Each screen offers only its own controls; `cancel` exists on one screen.
    assert sorted(choices.values()) == [("submit",), ("submit",), ("submit", "cancel")]

    # `cancel` is on `mandate` only, so `kyc` cannot name it.
    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "rules": [],
                "screen_patches": [
                    {
                        "screen_id": "kyc",
                        "elements": [],
                        "actions": [act("x", "Cancel from KYC", seg(1), "cancel")],
                        "rules": [],
                        "source_refs": [],
                    }
                ],
                "new_screens": [],
            }
        )


def test_a_screen_with_many_elements_offers_all_of_its_own():
    flow = make_flow(
        [
            scr(
                "registry",
                "Student registry",
                seg(1),
                elements=[el(f"field-{n}", f"Field {n}", seg(1)) for n in range(25)],
            ),
            scr("fees", "Fees", seg(2), elements=[el("pay", "Pay", seg(2))]),
        ]
    )
    model = build_transcript_additions_model(flow)

    additions = model.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "registry",
                    "elements": [],
                    "actions": [act("a", "Uses the last field", seg(1), "field-24")],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )
    assert patch_ownership_problems(flow, additions) == []


def test_a_screen_with_no_elements_can_only_say_null():
    flow = make_flow(
        [
            scr("audit-log", "Audit log", seg(1)),
            scr("home", "Home", seg(2), elements=[el("go", "Go", seg(2))]),
        ]
    )
    model = build_transcript_additions_model(flow)

    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "rules": [],
                "screen_patches": [
                    {
                        "screen_id": "audit-log",
                        "elements": [],
                        "actions": [act("x", "Uses a control", seg(1), "go")],
                        "rules": [],
                        "source_refs": [],
                    }
                ],
                "new_screens": [],
            }
        )

    accepted = model.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "audit-log",
                    "elements": [],
                    "actions": [act("x", "Happens automatically", seg(1), None)],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )
    assert patch_ownership_problems(flow, accepted) == []


# --- 4/5. new screens and new relationships ----------------------------------


def test_a_new_screen_keeps_screens_own_self_consistency_rule():
    """An action on a brand-new screen must name an element it declares."""
    flow = pharmacy()
    model = build_transcript_additions_model(flow)

    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "rules": [],
                "screen_patches": [],
                "new_screens": [
                    scr(
                        "returns-desk",
                        "Returns desk",
                        seg(5),
                        actions=[act("x", "Uses a control it lacks", seg(5), "nope")],
                    )
                ],
            }
        )


def test_a_new_screen_with_a_consistent_action_is_accepted_and_merges():
    flow = pharmacy()
    model = build_transcript_additions_model(flow)

    additions = model.model_validate(
        {
            "rules": [],
            "screen_patches": [],
            "new_screens": [
                scr(
                    "returns-desk",
                    "Returns desk",
                    seg(5),
                    elements=[el("start-return", "Start return", seg(5))],
                    actions=[act("begin", "Begin a return", seg(5), "start-return")],
                )
            ],
        }
    )
    merged = merge_additions(flow, additions)

    added = next(s for s in merged.screens if s.screen_id == "returns-desk")
    assert [(a.action_id, a.element_id) for a in added.actions] == [("begin", "start-return")]
    assert check_traceability(
        merged, {seg(1), seg(2), seg(5), seg(0)}, origin=Origin.AI_GENERATED
    ).ok


def test_a_new_screen_cannot_borrow_an_existing_screens_element():
    """`confirm-btn` is on `dispense`; a new screen declaring none owns none."""
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [],
            "new_screens": [scr("desk", "Desk", seg(5))],
        }
    )
    # The borrowed form cannot even be built, because `Screen` refuses it.
    with pytest.raises(ValidationError):
        TranscriptAdditions.model_validate(
            {
                "rules": [],
                "screen_patches": [],
                "new_screens": [
                    scr("desk", "Desk", seg(5), actions=[act("x", "B", seg(5), "confirm-btn")])
                ],
            }
        )
    assert patch_ownership_problems(flow, additions) == []


# --- 6. existing claims are unchanged ----------------------------------------


def test_existing_actions_and_elements_are_never_reassigned():
    flow = make_flow(
        [
            scr(
                "depot",
                "Depot",
                seg(1),
                elements=[el("book", "Book slot", seg(1))],
                actions=[act("book-slot", "Book a slot", seg(1), "book")],
            ),
            scr("report", "Report", seg(2), elements=[el("export", "Export", seg(2))]),
        ]
    )
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "depot",
                    "elements": [],
                    # Same action_id as the existing one: the merge skips it.
                    "actions": [act("book-slot", "SOMETHING ELSE", seg(9), None)],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    merged = merge_additions(flow, additions)
    depot = next(s for s in merged.screens if s.screen_id == "depot")

    assert [(a.action_id, a.element_id, a.description) for a in depot.actions] == [
        ("book-slot", "book", "Book a slot")
    ], "the existing action is untouched"


def test_a_patch_does_not_disturb_other_screens():
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "dispense",
                    "elements": [],
                    "actions": [act("a", "A", seg(1), "confirm-btn")],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    merged = merge_additions(flow, additions)
    other = next(s for s in merged.screens if s.screen_id == "stock-count")

    assert other == next(s for s in flow.screens if s.screen_id == "stock-count")


# --- 7/8. traceability and completeness survive ------------------------------


def test_traceability_survives_a_patch():
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [rl("r1", "Dispensing is logged.", seg(7))],
            "screen_patches": [
                {
                    "screen_id": "dispense",
                    "elements": [],
                    "actions": [act("a", "A", seg(1), "confirm-btn")],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    merged = attribute_screens(merge_additions(flow, additions))
    report = check_traceability(
        merged, {seg(0), seg(1), seg(2), seg(7)}, origin=Origin.AI_GENERATED
    )

    assert report.ok
    cited = {r.segment_id for s in merged.screens for r in s.iter_source_refs()}
    assert all(c.startswith("seg_") for c in cited)


def test_an_out_of_scope_citation_in_a_patch_still_fails_the_gate():
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [rl("r1", "Cites another document.", seg(999))],
            "screen_patches": [],
            "new_screens": [],
        }
    )

    merged = merge_additions(flow, additions)

    assert not check_traceability(merged, {seg(0), seg(1), seg(2)}, origin=Origin.AI_GENERATED).ok


def test_completeness_still_sees_a_patched_action_and_rule():
    """The previous fix's audit is unaffected by the new container."""
    from app.flow.transcript import (
        EvidenceCategory,
        EvidenceStanding,
        TranscriptEvidence,
        audit_coverage,
    )
    from app.schemas.enums import SourceConfidence
    from app.schemas.source import SourceRef

    flow = pharmacy()
    finding = TranscriptEvidence(
        evidence_id="ev_0001",
        category=EvidenceCategory.BUSINESS_RULE,
        standing=EvidenceStanding.CONFIRMED,
        normalized_statement="Dispensing is logged against the pharmacist.",
        source_refs=[SourceRef(segment_id=seg(7), confidence=SourceConfidence.EXPLICIT)],
    )
    assert not audit_coverage(flow, [finding], total_segments=20).ok

    additions = TranscriptAdditions.model_validate(
        {
            "rules": [rl("logged", "Dispensing is logged.", seg(7))],
            "screen_patches": [],
            "new_screens": [],
        }
    )
    merged = merge_additions(flow, additions)

    assert audit_coverage(merged, [finding], total_segments=20).ok


# --- 9/10/11/12. noise, languages, domains -----------------------------------


def test_paraphrased_and_noisy_descriptions_do_not_affect_ownership():
    """Ownership is decided on IDs. Prose cannot change the outcome."""
    flow = pharmacy()
    model = build_transcript_additions_model(flow)
    for description in (
        "uhh the confirm thing — yeah, press that",
        "CONFIRM (final, per Ravi)",
        "confirm dabao",
        "உறுதிப்படுத்து பொத்தானை அழுத்தவும்",
    ):
        additions = model.model_validate(
            {
                "rules": [],
                "screen_patches": [
                    {
                        "screen_id": "dispense",
                        "elements": [],
                        "actions": [act("a", description, seg(1), "confirm-btn")],
                        "rules": [],
                        "source_refs": [],
                    }
                ],
                "new_screens": [],
            }
        )
        assert patch_ownership_problems(flow, additions) == [], description


def test_a_hinglish_patch_is_scoped_the_same_way():
    flow = make_flow(
        [
            scr("pata", "Pata", seg(1), elements=[el("save-btn", "Save karein", seg(1))]),
            scr("bhugtan", "Bhugtan", seg(2), elements=[el("pay-btn", "Bhugtan karein", seg(2))]),
        ]
    )
    model = build_transcript_additions_model(flow)

    assert (
        patch_ownership_problems(
            flow,
            model.model_validate(
                {
                    "rules": [],
                    "screen_patches": [
                        {
                            "screen_id": "pata",
                            "elements": [],
                            "actions": [act("a", "Pata save karna", seg(1), "save-btn")],
                            "rules": [],
                            "source_refs": [],
                        }
                    ],
                    "new_screens": [],
                }
            ),
        )
        == []
    )
    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "rules": [],
                "screen_patches": [
                    {
                        "screen_id": "pata",
                        "elements": [],
                        "actions": [act("a", "Galat screen ka button", seg(1), "pay-btn")],
                        "rules": [],
                        "source_refs": [],
                    }
                ],
                "new_screens": [],
            }
        )


def test_a_tamil_patch_is_scoped_the_same_way():
    flow = make_flow(
        [
            scr("mugavari", "முகவரி", seg(1), elements=[el("sekari", "சேமி", seg(1))]),
            scr("panam", "பணம்", seg(2), elements=[el("sela", "செலுத்து", seg(2))]),
        ]
    )
    model = build_transcript_additions_model(flow)

    assert (
        patch_ownership_problems(
            flow,
            model.model_validate(
                {
                    "rules": [],
                    "screen_patches": [
                        {
                            "screen_id": "mugavari",
                            "elements": [],
                            "actions": [act("a", "முகவரியைச் சேமிக்கவும்", seg(1), "sekari")],
                            "rules": [],
                            "source_refs": [],
                        }
                    ],
                    "new_screens": [],
                }
            ),
        )
        == []
    )
    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "rules": [],
                "screen_patches": [
                    {
                        "screen_id": "mugavari",
                        "elements": [],
                        "actions": [act("a", "வேறு திரையின் பொத்தான்", seg(1), "sela")],
                        "rules": [],
                        "source_refs": [],
                    }
                ],
                "new_screens": [],
            }
        )


def test_duplicate_patches_for_one_screen_are_each_checked():
    """Cross-questioning produces repeats; each is held to the same screen."""
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "dispense",
                    "elements": [],
                    "actions": [act("a", "A", seg(1), "confirm-btn")],
                    "rules": [],
                    "source_refs": [],
                },
                {
                    "screen_id": "dispense",
                    "elements": [],
                    "actions": [act("b", "B", seg(1), "submit-btn")],
                    "rules": [],
                    "source_refs": [],
                },
            ],
            "new_screens": [],
        }
    )

    problems = patch_ownership_problems(flow, additions)

    assert len(problems) == 1
    assert "screen_patches[1]" in problems[0]


def test_a_requirement_spread_over_segments_patches_one_screen():
    flow = pharmacy()
    additions = TranscriptAdditions.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "dispense",
                    "elements": [],
                    "actions": [
                        {
                            "action_id": "a",
                            "description": "Established over three turns.",
                            "element_id": "confirm-btn",
                            "source_refs": [ref(seg(1)), ref(seg(2)), ref(seg(3))],
                        }
                    ],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )

    assert patch_ownership_problems(flow, additions) == []
    merged = merge_additions(flow, additions)
    action = next(s for s in merged.screens if s.screen_id == "dispense").actions[0]
    assert [r.segment_id for r in action.source_refs] == [seg(1), seg(2), seg(3)]


# --- the model's shape -------------------------------------------------------


def test_a_patch_has_no_self_consistency_rule_of_its_own():
    """Because a delta is not a screen. That rule is what rejected a valid answer."""
    patch = ScreenPatch.model_validate(
        {
            "screen_id": "any",
            "elements": [],
            "actions": [act("a", "A", seg(1), "an-element-not-here")],
            "rules": [],
            "source_refs": [],
        }
    )
    assert patch.actions[0].element_id == "an-element-not-here"


def test_one_variant_per_screen_each_pinned_to_one_screen():
    flow = make_flow(
        [
            scr("a", "A", seg(1), elements=[el("x", "X", seg(1))]),
            scr("b", "B", seg(2), elements=[el("y", "Y", seg(2))]),
            scr("c", "C", seg(3)),
        ]
    )
    schema = build_transcript_additions_model(flow).model_json_schema()

    patches = {
        name: definition
        for name, definition in schema["$defs"].items()
        if name.startswith("PatchFor_") and not name.endswith("_Action")
    }
    pinned = {definition["properties"]["screen_id"]["const"] for definition in patches.values()}

    assert pinned == {"a", "b", "c"}


def test_one_screen_needs_no_discriminator():
    flow = make_flow([scr("only", "Only", seg(1), elements=[el("x", "X", seg(1))])])
    model = build_transcript_additions_model(flow)

    additions = model.model_validate(
        {
            "rules": [],
            "screen_patches": [
                {
                    "screen_id": "only",
                    "elements": [],
                    "actions": [act("a", "A", seg(1), "x")],
                    "rules": [],
                    "source_refs": [],
                }
            ],
            "new_screens": [],
        }
    )
    assert patch_ownership_problems(flow, additions) == []


def test_no_screens_is_a_caller_bug():
    """`Flow` requires a screen, so an empty one can only be built unvalidated.

    Reaching the builder in that state means a caller skipped a stage, which is
    worth a loud failure rather than an empty union.
    """
    empty = Flow.model_construct(screens=[], name="f", source_refs=[])
    with pytest.raises(ValueError, match="no declared screens"):
        build_transcript_additions_model(empty)


def test_the_representation_container_cannot_add_navigation():
    """Ownership of `from_screen_id` / `action_id` is the navigation stage's job.

    Worth pinning: if additions could carry edges, they would need the same
    screen-scoped treatment `build_transcript_navigation_model` gives the
    navigation stage. They cannot, so an edge is only ever written there.
    """
    assert "navigation" not in TranscriptAdditions.model_fields
    with pytest.raises(ValidationError):
        TranscriptAdditions.model_validate(
            {
                "rules": [],
                "screen_patches": [],
                "new_screens": [],
                "navigation": [{"from_screen_id": "a", "to_screen_id": "b", "source_refs": []}],
            }
        )
