"""A screen must cite its source. When the model forgets, the artifact knows.

The failure behind this file: a 150-segment English run reached the final gate
and was rejected with

    traceability_error — problem_count 10, problem_kind missing_refs
    screens[1] … screens[10]: "screen carries no source_refs"

The capture settles every question about it. The purpose was
`flow_transcript_reconstruct` at attempt 0, so these screens came from the
**synthesis** stage and no splice had run — the representation stage never
executed. Nothing stripped anything: `screens[0]` carried its one reference
through the same code path, and all 31 elements and all 18 rules carried theirs.
The model simply cited the first screen and then stopped citing screens, while
citing everything else.

It was not under-instructed. The shared `TRACEABILITY_RULES` block, rule 2,
already says *"every screen, element, action, rule, navigation edge and
validation must carry at least one entry in its `source_refs`. An item with an
empty `source_refs` list will be rejected."* The model followed that 49 times
out of 60 in the same response. Nor can the schema carry the constraint: array
length bounds are stripped from what the model sees, because schema-constrained
decoding rejects the whole request when it sees one (`app.llm.gemini`).

So the citation is **derived**, not re-requested. Every one of those ten screens
held elements or rules that cited between one and five segments — the evidence
was already in the artifact and already in scope, just not on the screen. A
screen holding an element cited to `seg_x` is attested by `seg_x`, because that
element cannot be on a screen nothing described. That is an entailment of the
artifact's structure, not a judgement about the application.

What is deliberately *not* done: the validator is untouched, `source_refs` is
still required of every AI screen, and a screen with nothing traceable beneath
it still fails. This closes a hole in attribution; it does not make a screen out
of nothing.

Domains below are a transit ticketing system, a veterinary clinic, a warehouse
and a university registry — none of them ShopSphere — with Hinglish and Tamil
evidence among them, because the mechanism reads structure and never prose.
"""

import uuid

import pytest

from app.core.errors import TraceabilityError
from app.flow.traceability import Origin, check_traceability, validate_traceability
from app.flow.transcript import (
    FlowAdditions,
    attribute_screens,
    attributed_screens,
    merge_additions,
)
from app.schemas.enums import SourceConfidence
from app.schemas.flow import Flow, Screen

DOC = uuid.UUID("f6a7b8c9-d0e1-4f2a-3b4c-5d6e7f8091a2")


def seg(n: int) -> str:
    return f"seg_{DOC.hex[:6]}_{n:04d}"


def ref(segment_id: str, *, inferred: bool = False, reason: str = "because") -> dict:
    if inferred:
        return {
            "segment_id": segment_id,
            "confidence": "inferred",
            "inference_reason": reason,
        }
    return {"segment_id": segment_id, "confidence": "explicit"}


def element(
    element_id: str, label: str, segments: list[str], validations: list[dict] | None = None
):
    return {
        "element_id": element_id,
        "label": label,
        "element_type": "text_input",
        "validations": validations or [],
        "source_refs": [ref(s) for s in segments],
    }


def action(action_id: str, description: str, segments: list[str]):
    return {
        "action_id": action_id,
        "description": description,
        "source_refs": [ref(s) for s in segments],
    }


def rule(rule_id: str, description: str, segments: list[str]):
    return {
        "rule_id": rule_id,
        "description": description,
        "source_refs": [ref(s) for s in segments],
    }


def screen(screen_id: str, name: str, *, refs: list[str] | None = None, **parts) -> dict:
    return {
        "screen_id": screen_id,
        "name": name,
        "elements": parts.get("elements", []),
        "actions": parts.get("actions", []),
        "rules": parts.get("rules", []),
        "source_refs": [ref(s) for s in (refs or [])],
    }


def flow(screens: list[dict], *, rules: list[dict] | None = None, cite: str) -> Flow:
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "flow",
            "entry_screen_id": screens[0]["screen_id"],
            "screens": screens,
            "navigation": [],
            "rules": rules or [],
            "source_refs": [ref(cite)],
        }
    )


def scope(*segment_ids: str) -> set[str]:
    return set(segment_ids)


def derived_segments(s: Screen) -> list[str]:
    return [r.segment_id for r in s.source_refs]


# --- 1. an AI screen with missing refs but traceable children ------------------


def test_a_screen_with_no_refs_is_attributed_from_its_own_children():
    """A transit ticketing app. The screen cites nothing; its field cites a turn."""
    before = flow(
        [
            screen(
                "fare-selection",
                "Fare selection",
                elements=[element("zone", "Travel zone", [seg(4)])],
            )
        ],
        cite=seg(4),
    )
    allowed = scope(seg(4))
    assert not check_traceability(before, allowed, origin=Origin.AI_GENERATED).ok

    after = attribute_screens(before)

    assert check_traceability(after, allowed, origin=Origin.AI_GENERATED).ok
    assert derived_segments(after.screens[0]) == [seg(4)]


def test_every_descendant_kind_can_attribute_a_screen():
    """Elements, element validations, actions and screen rules all count."""
    cases = {
        "element": screen(
            "intake", "Patient intake", elements=[element("species", "Species", [seg(10)])]
        ),
        # A validation's citation counts too. Its element must carry its own
        # citation as well — an uncited element is itself a traceability
        # failure — so this case asserts the validation's segment is collected
        # *in addition*, which `test_a_validations_segment_is_collected` checks.
        "validation": screen(
            "intake",
            "Patient intake",
            elements=[
                element(
                    "weight",
                    "Weight",
                    [seg(10)],
                    validations=[{"description": "Positive", "source_refs": [ref(seg(10))]}],
                )
            ],
        ),
        "action": screen("intake", "Patient intake", actions=[action("admit", "Admit", [seg(10)])]),
        "rule": screen(
            "intake", "Patient intake", rules=[rule("fast", "Fasted 8 hours", [seg(10)])]
        ),
    }
    for kind, spec in cases.items():
        after = attribute_screens(flow([spec], cite=seg(10)))
        assert derived_segments(after.screens[0]) == [seg(10)], kind
        assert check_traceability(after, scope(seg(10)), origin=Origin.AI_GENERATED).ok, kind


# --- 2. derived safely ---------------------------------------------------------


def test_a_validations_segment_is_collected():
    """A constraint established on a later turn than the field it constrains."""
    after = attribute_screens(
        flow(
            [
                screen(
                    "dosage",
                    "Dosage",
                    elements=[
                        element(
                            "mg",
                            "Milligrams",
                            [seg(10)],
                            validations=[
                                {
                                    "description": "At most 500 mg.",
                                    "source_refs": [ref(seg(11))],
                                }
                            ],
                        )
                    ],
                )
            ],
            cite=seg(10),
        )
    )

    assert derived_segments(after.screens[0]) == [seg(10), seg(11)]
    assert check_traceability(after, scope(seg(10), seg(11)), origin=Origin.AI_GENERATED).ok


def test_a_derived_reference_is_inferred_and_says_where_it_came_from():
    """It is not the model's explicit claim, so it is not recorded as one."""
    after = attribute_screens(
        flow(
            [screen("bay", "Loading bay", elements=[element("dock", "Dock number", [seg(7)])])],
            cite=seg(7),
        )
    )
    derived = after.screens[0].source_refs[0]

    assert derived.confidence is SourceConfidence.INFERRED
    assert derived.inference_reason
    assert "dock" in derived.inference_reason, "the descendant it came from is named"
    assert "element" in derived.inference_reason


def test_existing_refs_are_never_overwritten_or_extended():
    """The model's own attribution wins, whatever its children cite."""
    before = flow(
        [
            screen(
                "enrolment",
                "Course enrolment",
                refs=[seg(1)],
                elements=[element("course", "Course code", [seg(2), seg(3)])],
            )
        ],
        cite=seg(1),
    )

    after = attribute_screens(before)

    assert derived_segments(after.screens[0]) == [seg(1)], "untouched"
    assert after.screens[0].source_refs[0].confidence is SourceConfidence.EXPLICIT


def test_duplicate_citations_collapse_and_order_is_stable():
    before = flow(
        [
            screen(
                "ledger",
                "Fees ledger",
                elements=[
                    element("fee", "Fee", [seg(9), seg(5)]),
                    element("due", "Due date", [seg(5), seg(2)]),
                ],
                rules=[rule("late", "Late fee after 30 days", [seg(9)])],
            )
        ],
        cite=seg(9),
    )

    after = attribute_screens(before)

    assert derived_segments(after.screens[0]) == [seg(9), seg(5), seg(2)], (
        "traversal order, deduped"
    )


def test_attribution_is_deterministic():
    before = flow(
        [
            screen(
                "roster",
                "Roster",
                elements=[element("shift", "Shift", [seg(3), seg(8)])],
                rules=[rule("cap", "Max 6 shifts", [seg(8), seg(1)])],
            )
        ],
        cite=seg(3),
    )
    assert attribute_screens(before) == attribute_screens(before)


def test_nothing_outside_the_screen_is_read():
    """Not flow-level rules, and not navigation. Only the screen's own subtree."""
    before = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "entry_screen_id": "a",
            "screens": [
                screen("a", "A", refs=[seg(1)]),
                # No children at all, but the flow has a rule and an edge.
                screen("b", "B"),
            ],
            "navigation": [
                {
                    "from_screen_id": "a",
                    "to_screen_id": "b",
                    "source_refs": [ref(seg(50))],
                }
            ],
            "rules": [rule("global", "A global rule", [seg(60)])],
            "source_refs": [ref(seg(1))],
        }
    )

    after = attribute_screens(before)

    assert after.screens[1].source_refs == [], "no flow rule or edge was borrowed"
    assert not check_traceability(
        after, scope(seg(1), seg(50), seg(60)), origin=Origin.AI_GENERATED
    ).ok


# --- 3. a screen with no traceable descendants still fails ---------------------


def test_a_screen_with_nothing_beneath_it_still_fails():
    """The hole closed is attribution, not invention."""
    before = flow([screen("ghost", "Nothing described this")], cite=seg(1))

    after = attribute_screens(before)

    assert after.screens[0].source_refs == []
    report = check_traceability(after, scope(seg(1)), origin=Origin.AI_GENERATED)
    assert not report.ok
    assert [p.kind.value for p in report.problems] == ["missing_refs"]
    with pytest.raises(TraceabilityError):
        validate_traceability(after, scope(seg(1)), origin=Origin.AI_GENERATED)


def test_children_that_cite_nothing_cannot_attribute_a_screen():
    """An uncited child is not evidence, so it contributes nothing."""
    before = flow([screen("blank", "Blank", elements=[element("field", "Field", [])])], cite=seg(1))

    after = attribute_screens(before)

    assert after.screens[0].source_refs == []
    assert not check_traceability(after, scope(seg(1)), origin=Origin.AI_GENERATED).ok


# --- 4. out-of-scope refs still fail ------------------------------------------


def test_a_derived_reference_outside_the_scope_still_fails():
    """Derivation is not a way around the scope check.

    The child cites a segment from another document. Deriving it onto the screen
    propagates the problem rather than hiding it — and the gate rejects both.
    """
    before = flow([screen("smuggler", "S", elements=[element("f", "F", [seg(999)])])], cite=seg(1))

    after = attribute_screens(before)
    report = check_traceability(after, scope(seg(1)), origin=Origin.AI_GENERATED)

    assert derived_segments(after.screens[0]) == [seg(999)], "nothing is invented or laundered"
    assert not report.ok
    assert "unknown_segment" in {p.kind.value for p in report.problems}


def test_a_malformed_segment_id_is_not_laundered_into_a_screen():
    before = flow(
        [screen("bad", "B", elements=[element("f", "F", ["not-a-segment-id"])])], cite=seg(1)
    )

    after = attribute_screens(before)
    kinds = {
        p.kind.value
        for p in check_traceability(after, scope(seg(1)), origin=Origin.AI_GENERATED).problems
    }

    assert kinds & {"malformed_segment_id", "unknown_segment"}


# --- 10. no false inheritance between unrelated screens -----------------------


def test_one_screens_citation_never_reaches_another():
    """Two unrelated screens in a warehouse app, each attributed from its own."""
    before = flow(
        [
            screen("inbound", "Inbound", elements=[element("asn", "ASN", [seg(11)])]),
            screen("outbound", "Outbound", elements=[element("wave", "Wave", [seg(22)])]),
            screen("returns", "Returns", rules=[rule("rma", "RMA within 30 days", [seg(33)])]),
        ],
        cite=seg(11),
    )

    after = attribute_screens(before)

    assert derived_segments(after.screens[0]) == [seg(11)]
    assert derived_segments(after.screens[1]) == [seg(22)]
    assert derived_segments(after.screens[2]) == [seg(33)]


def test_an_uncited_screen_beside_a_cited_one_does_not_borrow_it():
    """The adjacent-screen case, which is how a false attribution would appear."""
    before = flow(
        [
            screen("rich", "Rich", refs=[seg(1)], elements=[element("a", "A", [seg(1)])]),
            screen("poor", "Poor"),
        ],
        cite=seg(1),
    )

    after = attribute_screens(before)

    assert after.screens[1].source_refs == []
    assert not check_traceability(after, scope(seg(1)), origin=Origin.AI_GENERATED).ok


# --- 6/7/8/9. domains, noise, languages, contradictions -----------------------


def test_a_hinglish_evidence_trail_attributes_a_screen():
    before = flow(
        [
            screen(
                "pata",
                "Delivery address",
                elements=[
                    element(
                        "pincode",
                        "PIN code",
                        [seg(12)],
                        validations=[
                            {
                                "description": "Pincode six digit ka hona chahiye.",
                                "source_refs": [ref(seg(12))],
                            }
                        ],
                    )
                ],
            )
        ],
        cite=seg(12),
    )

    after = attribute_screens(before)

    assert derived_segments(after.screens[0]) == [seg(12)]
    assert check_traceability(after, scope(seg(12)), origin=Origin.AI_GENERATED).ok


def test_a_tamil_evidence_trail_attributes_a_screen():
    before = flow(
        [
            screen(
                "thodarbu",
                "தொடர்பு விவரங்கள்",
                rules=[rule("ondru", "ஒரு ஆர்டருக்கு ஒரு தள்ளுபடி மட்டுமே.", [seg(13)])],
            )
        ],
        cite=seg(13),
    )

    after = attribute_screens(before)

    assert derived_segments(after.screens[0]) == [seg(13)]
    assert check_traceability(after, scope(seg(13)), origin=Origin.AI_GENERATED).ok


def test_paraphrased_and_noisy_wording_is_irrelevant():
    """Attribution reads citations, never text. Prose cannot change the outcome."""
    wordings = [
        "Uhh so the, the zone picker thing — yeah that one",
        "ZONE SELECTOR (final)",
        "zone ka dropdown",
        "மண்டலத் தேர்வு",
    ]
    for label in wordings:
        after = attribute_screens(
            flow([screen("z", "Z", elements=[element("zone", label, [seg(4)])])], cite=seg(4))
        )
        assert derived_segments(after.screens[0]) == [seg(4)], label


def test_contradictory_children_both_attribute_the_screen():
    """Two rules that disagree still both attest that the screen exists.

    Attribution does not adjudicate: the screen gains both citations, and the
    contradiction stays visible in the rules themselves for a human to resolve.
    """
    before = flow(
        [
            screen(
                "refunds",
                "Refunds",
                rules=[
                    rule("seven", "Refunds are issued within 7 days.", [seg(30)]),
                    rule("fourteen", "Refunds may take 14 days; this was disputed.", [seg(31)]),
                ],
            )
        ],
        cite=seg(30),
    )

    after = attribute_screens(before)

    assert derived_segments(after.screens[0]) == [seg(30), seg(31)]
    assert {r.rule_id for r in after.screens[0].rules} == {"seven", "fourteen"}


def test_a_requirement_spread_over_several_segments_contributes_all_of_them():
    before = flow(
        [
            screen(
                "booking",
                "Booking",
                elements=[element("window", "Pickup window", [seg(20), seg(21), seg(22)])],
            )
        ],
        cite=seg(20),
    )

    after = attribute_screens(before)

    assert derived_segments(after.screens[0]) == [seg(20), seg(21), seg(22)]


def test_a_human_edited_flow_is_not_attributed_against_its_will():
    """Attribution is for AI output. A human-edited artifact may carry unsourced
    items by design, and the validator already exempts it — so an uncited screen
    there is not a failure this needs to pre-empt."""
    before = flow([screen("manual", "Added by a reviewer")], cite=seg(1))

    assert check_traceability(before, scope(seg(1)), origin=Origin.HUMAN_EDITED).ok


# --- 5. representation-added screens ------------------------------------------


def test_a_screen_introduced_by_a_splice_is_attributed():
    """The representation stage can add a screen; it gets the same treatment."""
    base = flow([screen("start", "Start", refs=[seg(1)])], cite=seg(1))
    additions = FlowAdditions.model_validate(
        {
            "rules": [],
            "screens": [screen("new", "Added later", elements=[element("f", "F", [seg(40)])])],
        }
    )

    spliced = attribute_screens(merge_additions(base, additions))

    assert derived_segments(spliced.screens[0]) == [seg(1)], "the original is untouched"
    assert derived_segments(spliced.screens[1]) == [seg(40)]
    assert check_traceability(spliced, scope(seg(1), seg(40)), origin=Origin.AI_GENERATED).ok


def test_a_splice_that_extends_a_screen_keeps_the_screens_own_refs():
    """Extension adds children; it must not disturb an existing attribution."""
    base = flow(
        [screen("s", "S", refs=[seg(1)], elements=[element("a", "A", [seg(1)])])], cite=seg(1)
    )
    additions = FlowAdditions.model_validate(
        {
            "rules": [],
            "screens": [screen("s", "S", elements=[element("b", "B", [seg(2)])])],
        }
    )

    spliced = attribute_screens(merge_additions(base, additions))

    assert derived_segments(spliced.screens[0]) == [seg(1)]
    assert {e.element_id for e in spliced.screens[0].elements} == {"a", "b"}


# --- the pure helper, and the shape of the real failure -----------------------


def test_attributed_screens_returns_screens_and_touches_nothing_else():
    original = [
        Screen.model_validate(screen("a", "A", elements=[element("x", "X", [seg(1)])])),
        Screen.model_validate(screen("b", "B", refs=[seg(2)])),
    ]

    result = attributed_screens(original)

    assert [s.screen_id for s in result] == ["a", "b"]
    assert result[1] is original[1], "an already-cited screen is returned as-is"
    assert original[0].source_refs == [], "the input is not mutated"


def test_an_empty_screen_list_is_accepted():
    assert attributed_screens([]) == []


def test_the_shape_of_the_real_failure_is_resolved():
    """Eleven screens, one cited, ten with cited children — the captured run.

    Rebuilt synthetically at the same shape rather than from the ShopSphere
    artifact, so this keeps testing the mechanism after that file is gone.
    """
    screens = [screen("s0", "S0", refs=[seg(0)], elements=[element("e0", "E0", [seg(0)])])]
    screens += [
        screen(
            f"s{n}",
            f"S{n}",
            elements=[element(f"e{n}", f"E{n}", [seg(n)])],
            rules=[rule(f"r{n}", f"R{n}", [seg(n + 100)])],
        )
        for n in range(1, 11)
    ]
    before = flow(screens, cite=seg(0))
    allowed = scope(*(seg(n) for n in range(11)), *(seg(n + 100) for n in range(1, 11)))

    report_before = check_traceability(before, allowed, origin=Origin.AI_GENERATED)
    after = attribute_screens(before)
    report_after = check_traceability(after, allowed, origin=Origin.AI_GENERATED)

    assert len(report_before.problems) == 10
    assert {p.kind.value for p in report_before.problems} == {"missing_refs"}
    assert report_after.ok
    assert derived_segments(after.screens[0]) == [seg(0)], "the cited screen is unchanged"
    for n in range(1, 11):
        assert derived_segments(after.screens[n]) == [seg(n), seg(n + 100)]
