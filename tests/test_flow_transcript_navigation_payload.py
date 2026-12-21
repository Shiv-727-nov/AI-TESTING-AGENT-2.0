"""Navigation is shown the findings an edge could carry, and not the rest.

The failure behind this file: run `0cfc5aa3-08fe-406a-9e76-df5949c280d0` reached
navigation as its 21st provider call and got Vertex 429 RESOURCE_EXHAUSTED.
Request pacing was not at fault and the telemetry proves it — nine transitions
in that run show a start-to-start gap of exactly 6.000s, and at the moment of
the 429 the preceding 60 seconds held **one** request, the lowest rate of the
whole run. What was distinctive was volume: synthesis had just consumed 26,131
tokens and returned 2.0 seconds earlier, and navigation was itself a
15,409-15,614-token request on this transcript — the second largest call in the
run.

It was that large because `build_transcript_navigation_prompt` rendered the
**entire** findings index, ~180-200 items, immediately after synthesis had
consumed the same index. Most of it could not have affected an edge: a finding
about decimal arithmetic, an idempotent webhook or a password rule is
represented by a rule, and `audit_coverage` would never accept a navigation edge
as its representation.

So the stage is now shown `navigation_evidence(evidence)` — the findings whose
category admits `ClaimKind.NAVIGATION` in `CATEGORY_CLAIMS`. Deriving the set
from that mapping rather than listing categories by hand is what gives the
invariant worth having: **navigation is never asked to represent a finding it
cannot see, and the completeness gate can never demand an edge for a finding
navigation was not shown.** A hand-picked list would break that the first time
either mapping moved.

Nothing is discarded. Every finding remains in the merged evidence set, in
synthesis, in the coverage audit and in the representation stage. It is absent
from *this one prompt* because another stage owns it.

Domains below are a rail ticketing system, a telehealth clinic and a customs
broker, in English, Hinglish and Tamil.
"""

import uuid
from collections import Counter

import pytest

from app.config import Settings
from app.flow.prompt import FlowPromptContext, build_transcript_navigation_prompt
from app.flow.transcript import (
    CATEGORY_CLAIMS,
    NAVIGATION_EVIDENCE_CATEGORIES,
    ClaimKind,
    EvidenceCategory,
    EvidenceStanding,
    TranscriptEvidence,
    build_transcript_navigation_model,
    chunk_segments,
    navigation_evidence,
)
from app.llm.pricing import estimate_text_tokens
from app.schemas.enums import SourceConfidence, SourceType
from app.schemas.flow import Action, Element, Screen
from app.schemas.source import SourceRef, SourceSegment

DOC = uuid.UUID("0cfc5aa3-08fe-406a-9e76-df5949c280d0")

#: What the real run's navigation call measured, both times it completed on this
#: transcript. The regression at the bottom of this file is anchored to it.
REAL_NAVIGATION_INPUT_TOKENS = 15_614


def seg(n: int) -> str:
    return f"seg_{DOC.hex[:6]}_{n:04d}"


def ref(n: int, *, inferred: bool = False) -> SourceRef:
    if inferred:
        return SourceRef(
            segment_id=seg(n),
            confidence=SourceConfidence.INFERRED,
            inference_reason="the movement follows from the surrounding turns",
        )
    return SourceRef(segment_id=seg(n), confidence=SourceConfidence.EXPLICIT)


def finding(
    evidence_id: str,
    category: str,
    statement: str,
    segments: list[int],
    *,
    standing: str = "confirmed",
    open_question: str | None = None,
    inferred: bool = False,
) -> TranscriptEvidence:
    return TranscriptEvidence(
        evidence_id=evidence_id,
        category=EvidenceCategory(category),
        standing=EvidenceStanding(standing),
        normalized_statement=statement,
        source_refs=[ref(n, inferred=inferred) for n in segments],
        open_question=open_question,
    )


def screens(count: int, *, elements: int = 3, actions: int = 2) -> list[Screen]:
    return [
        Screen(
            screen_id=f"screen-{i}",
            name=f"Screen {i}",
            source_refs=[ref(i)],
            elements=[
                Element(
                    element_id=f"el-{i}-{k}",
                    label=f"Control {k}",
                    element_type="button",
                    source_refs=[ref(i)],
                )
                for k in range(elements)
            ],
            actions=[
                Action(action_id=f"act-{i}-{k}", description=f"Do {k}", source_refs=[ref(i)])
                for k in range(actions)
            ],
        )
        for i in range(count)
    ]


def context() -> FlowPromptContext:
    return FlowPromptContext(project_name="Rail", project_description="ticketing")


def prompt_tokens(evidence, screen_list) -> int:
    prompt = build_transcript_navigation_prompt(
        context(), evidence, screens=screen_list, segment_ids=[seg(n) for n in range(150)]
    )
    return estimate_text_tokens(prompt.system + prompt.user, chars_per_token=3.0)


# --- 1/2. what is in, what is out, and why --------------------------------------


def test_the_retained_set_is_exactly_what_an_edge_could_represent():
    """The invariant, asserted against the mapping rather than a list.

    If this ever disagrees, either the filter or `CATEGORY_CLAIMS` has moved and
    the two must be reconciled — which is the point of deriving one from the
    other.
    """
    for category in EvidenceCategory:
        admits_edge = ClaimKind.NAVIGATION in CATEGORY_CLAIMS[category]
        assert (category in NAVIGATION_EVIDENCE_CATEGORIES) is admits_edge, category


def test_movement_relevant_evidence_reaches_the_prompt():
    """A rail ticketing flow. Each of these could be drawn as an edge."""
    movement = [
        finding("ev_0001", "navigation", "Choosing a fare opens the seat map.", [4]),
        finding("ev_0002", "state_transition", "Paying moves the booking to issued.", [5]),
        finding("ev_0003", "authorization", "A guest is sent to sign-in before payment.", [6]),
        finding("ev_0004", "user_action", "The passenger taps Continue to review.", [7]),
        finding("ev_0005", "screen", "There is a seat map screen.", [8]),
        finding("ev_0006", "element", "Continue sits at the foot of the fare page.", [9]),
    ]

    kept = navigation_evidence(movement)

    assert [item.evidence_id for item in kept] == [item.evidence_id for item in movement]
    rendered = build_transcript_navigation_prompt(
        context(), kept, screens=screens(3), segment_ids=[seg(n) for n in range(150)]
    ).user
    for item in movement:
        assert item.evidence_id in rendered


def test_evidence_that_no_edge_could_represent_is_excluded():
    """Rules, limits, security and arithmetic belong to another stage."""
    unrelated = [
        finding("ev_0101", "payment_behavior", "Refunds settle in three days.", [10]),
        finding("ev_0102", "security", "Card details are never stored by the client.", [11]),
        finding("ev_0103", "concurrency", "Seat holds are locked server side.", [12]),
        finding("ev_0104", "data_behavior", "Fares are held in minor units.", [13]),
        finding("ev_0105", "boundary", "A booking of exactly nine seats is accepted.", [14]),
        finding("ev_0106", "business_rule", "One discount per booking.", [15]),
        finding("ev_0107", "api_contract", "The fares API returns a quote id.", [16]),
        finding("ev_0108", "validation", "The card number must pass Luhn.", [17]),
        finding("ev_0109", "error_behavior", "A declined card shows an inline error.", [18]),
        finding("ev_0110", "recovery_behavior", "A dropped session restores the basket.", [19]),
        finding("ev_0111", "accessibility", "The seat map is keyboard reachable.", [20]),
        finding("ev_0112", "browser_support", "Safari 16 is supported.", [21]),
    ]

    assert navigation_evidence(unrelated) == []
    rendered = build_transcript_navigation_prompt(
        context(), [], screens=screens(3), segment_ids=[seg(n) for n in range(150)]
    ).user
    for item in unrelated:
        assert item.evidence_id not in rendered
    assert "return an empty navigation list" in rendered
    assert "Do not invent an edge" in rendered


def test_nothing_is_discarded_only_withheld_from_this_prompt():
    """The filter is a view, not a deletion: the input is untouched."""
    mixed = [
        finding("ev_0001", "navigation", "A moves to B.", [1]),
        finding("ev_0002", "security", "Tokens are short lived.", [2]),
    ]
    before = [item.model_dump() for item in mixed]

    kept = navigation_evidence(mixed)

    assert [item.model_dump() for item in mixed] == before, "the caller's list is unchanged"
    assert len(kept) == 1
    assert kept[0] is mixed[0], "the same object, not a copy"


# --- 3/4/5. ordering, identity, citations, standing -----------------------------


def test_the_retained_order_is_the_input_order():
    mixed = []
    for n in range(40):
        category = ("navigation", "security", "state_transition", "business_rule")[n % 4]
        mixed.append(finding(f"ev_{n:04d}", category, f"statement {n}", [n]))

    kept = navigation_evidence(mixed)
    expected = [i.evidence_id for i in mixed if i.category in NAVIGATION_EVIDENCE_CATEGORIES]

    assert [i.evidence_id for i in kept] == expected
    assert navigation_evidence(mixed) == navigation_evidence(mixed), "deterministic"


def test_evidence_ids_and_citations_survive_the_filter():
    item = finding(
        "ev_0042",
        "state_transition",
        "Cancelling returns the traveller to the itinerary.",
        [30, 31, 32],
    )

    kept = navigation_evidence([item, finding("ev_0043", "security", "x", [33])])

    assert [i.evidence_id for i in kept] == ["ev_0042"]
    assert [r.segment_id for r in kept[0].source_refs] == [seg(30), seg(31), seg(32)]
    rendered = build_transcript_navigation_prompt(
        context(), kept, screens=screens(2), segment_ids=[seg(n) for n in range(150)]
    ).user
    for n in (30, 31, 32):
        assert seg(n) in rendered, "the prompt still names the original segments"
    assert "ev_0042" in rendered


@pytest.mark.parametrize("standing", ["confirmed", "suggested", "unresolved"])
def test_standing_survives_the_filter_and_reaches_the_prompt(standing: str):
    item = finding(
        "ev_0001",
        "navigation",
        "A dropped payment may return the user to the basket.",
        [40],
        standing=standing,
        open_question="Does it?" if standing == "unresolved" else None,
    )

    kept = navigation_evidence([item])

    assert kept[0].standing is EvidenceStanding(standing)
    rendered = build_transcript_navigation_prompt(
        context(), kept, screens=screens(2), segment_ids=[seg(n) for n in range(150)]
    ).user
    assert standing in rendered
    if standing == "unresolved":
        assert "Does it?" in rendered


def test_inference_semantics_survive_the_filter():
    item = finding(
        "ev_0001", "state_transition", "Approval advances the claim.", [50], inferred=True
    ).model_copy(update={"inference_reason": "the approval step implies the move"})

    kept = navigation_evidence([item])

    assert kept[0].source_refs[0].confidence is SourceConfidence.INFERRED
    assert kept[0].source_refs[0].inference_reason, "the per-citation reason survives"
    rendered = build_transcript_navigation_prompt(
        context(), kept, screens=screens(2), segment_ids=[seg(n) for n in range(150)]
    ).user
    assert "inferred because" in rendered, "and the prompt says the finding is inferred"


# --- 6/7. ownership is untouched ------------------------------------------------


def test_navigation_ownership_is_still_enforced_by_the_schema():
    """The filter changes the prompt, never the schema that constrains the answer."""
    from app.flow.transcript import Flow

    flow_screens = screens(3)
    model = build_transcript_navigation_model(flow_screens)
    schema = model.model_json_schema()

    variants = [
        definition
        for name, definition in schema["$defs"].items()
        if name.startswith("NavigationFrom_")
    ]
    assert len(variants) == 3
    assert Flow is not None  # imported for the symbol check only


def test_the_same_action_name_on_two_screens_stays_scoped():
    """A telehealth clinic where every screen has a `submit`."""
    flow_screens = [
        Screen(
            screen_id=f"step-{i}",
            name=f"Step {i}",
            source_refs=[ref(i)],
            actions=[Action(action_id="submit", description="Submit", source_refs=[ref(i)])],
        )
        for i in range(3)
    ]
    schema = build_transcript_navigation_model(flow_screens).model_json_schema()

    for name, definition in schema["$defs"].items():
        if not name.startswith("NavigationFrom_"):
            continue
        pinned = definition["properties"]["from_screen_id"]
        assert pinned.get("const") or len(pinned.get("enum", [])) == 1
        trigger = definition["properties"]["action_id"]["anyOf"][0]
        assert trigger.get("const", (trigger.get("enum") or [None])[0]) == "submit"


def test_the_prompt_still_carries_the_screen_and_action_catalogue():
    """Filtering evidence must not touch what navigation needs to reference."""
    rendered = build_transcript_navigation_prompt(
        context(),
        [finding("ev_0001", "navigation", "A to B.", [1])],
        screens=screens(4),
        segment_ids=[seg(n) for n in range(150)],
    ).user

    for i in range(4):
        assert f"[screen-{i}]" in rendered
        for k in range(2):
            assert f"act-{i}-{k}" in rendered


# --- 8/9/10. generalization: domains, languages, noise --------------------------


def test_the_filter_reads_categories_and_never_prose():
    """A customs broker, in three languages, with identical outcomes."""
    wordings = [
        "Submitting the declaration opens the duty summary.",
        "Declaration submit karne par duty summary khul jaati hai.",
        "அறிவிப்பைச் சமர்ப்பித்ததும் வரிச் சுருக்கம் திறக்கும்.",
        "uhh so then it — yeah it goes to the duty screen, the summary one",
        "DUTY SUMMARY (after submit) !!!",
    ]
    for statement in wordings:
        kept = navigation_evidence([finding("ev_0001", "navigation", statement, [60])])
        assert len(kept) == 1, statement

    # And a non-movement category is excluded whatever language it is written in.
    for statement in wordings:
        assert navigation_evidence([finding("ev_0002", "security", statement, [61])]) == []


def test_duplicated_findings_are_each_retained():
    """Repetition and cross-questioning produce near-duplicates; both are kept."""
    duplicates = [
        finding("ev_0001", "state_transition", "Approval advances the file.", [70]),
        finding("ev_0002", "state_transition", "Once approved, the file advances.", [71]),
    ]
    assert len(navigation_evidence(duplicates)) == 2


def test_contradictory_findings_both_reach_navigation():
    """Neither side is chosen by the filter; the standing distinction survives."""
    contested = [
        finding("ev_0001", "navigation", "Cancelling returns to the basket.", [80]),
        finding(
            "ev_0002",
            "navigation",
            "Cancelling returns to the basket.",
            [81],
            standing="unresolved",
            open_question="Basket or home?",
        ),
    ]

    kept = navigation_evidence(contested)

    assert len(kept) == 2
    assert {i.standing for i in kept} == {
        EvidenceStanding.CONFIRMED,
        EvidenceStanding.UNRESOLVED,
    }


def test_a_transcript_with_no_movement_at_all_is_handled():
    """A conversation can establish only rules. An empty plan is the honest answer."""
    rules_only = [finding(f"ev_{n:04d}", "business_rule", f"rule {n}", [n]) for n in range(30)]

    assert navigation_evidence(rules_only) == []
    prompt = build_transcript_navigation_prompt(
        context(), [], screens=screens(3), segment_ids=[seg(n) for n in range(150)]
    )
    assert "(0)" in prompt.user
    assert "return an empty navigation list" in prompt.user


def test_many_screens_and_actions_still_render():
    """Catalogue growth is navigation's real input, and it is proportional."""
    small = prompt_tokens([finding("ev_0001", "navigation", "A to B.", [1])], screens(5))
    large = prompt_tokens([finding("ev_0001", "navigation", "A to B.", [1])], screens(40))

    assert large > small
    assert large < 12_000, "40 screens with controls is still a modest request"


# --- 11/12. the measured reduction, at the real run's scale ---------------------


#: The category mix of a 183-finding set — the count the failing run reported.
#: Modelled from the ~45 unrepresented items the earlier completeness failure
#: listed, with structural categories weighted up because synthesis had already
#: carried most of those (so they are under-represented in the unrepresented
#: tail). It is a shape, not a transcript: nothing here depends on the words.
REAL_SCALE_MIX = {
    "business_rule": 24,
    "api_contract": 20,
    "state_transition": 18,
    "data_behavior": 17,
    "validation": 16,
    "element": 14,
    "user_action": 13,
    "concurrency": 11,
    "security": 10,
    "payment_behavior": 9,
    "screen": 8,
    "navigation": 7,
    "boundary": 6,
    "error_behavior": 4,
    "authorization": 3,
    "recovery_behavior": 2,
    "ambiguity": 1,
}


def real_scale_evidence() -> list[TranscriptEvidence]:
    """183 findings rendered at the size the real ones rendered at.

    Calibrated, not guessed: the statement length and citation count are set so
    the *unfiltered* prompt lands within a few percent of the 15,409-15,614
    input tokens the provider actually metered for this stage on this
    transcript, which `test_the_modelled_baseline_matches_the_measured_call`
    checks. Without that the reduction below would be a ratio between two
    invented numbers.
    """
    evidence: list[TranscriptEvidence] = []
    n = 0
    for category, count in REAL_SCALE_MIX.items():
        for _ in range(count):
            evidence.append(
                finding(
                    f"ev_{n:04d}",
                    category,
                    f"A {category.replace('_', ' ')} requirement the conversation "
                    f"established about how the system behaves in case {n}, written "
                    f"as one sentence in the vocabulary of the segments.",
                    [n % 150, (n + 7) % 150, (n + 23) % 150],
                )
            )
            n += 1
    return evidence


def test_the_modelled_baseline_matches_the_measured_call():
    """The fixture is anchored to reality, so the ratio below means something."""
    old = prompt_tokens(real_scale_evidence(), screens(11))

    # Within 20% of what the provider metered. A character-count estimate
    # against a real tokenizer will not land closer than that, and a tighter
    # band would be fitting the fixture rather than checking it.
    assert 0.8 <= old / REAL_NAVIGATION_INPUT_TOKENS <= 1.2, (
        f"modelled {old} against a metered {REAL_NAVIGATION_INPUT_TOKENS}"
    )


def test_the_real_scale_mix_is_the_size_the_run_reported():
    assert sum(REAL_SCALE_MIX.values()) == 183


def test_the_navigation_prompt_is_materially_smaller_at_real_scale():
    """The regression for the actual failure.

    The old prompt estimates at ~14.5k tokens against the 15,409-15,614 the real
    calls measured, so the model tracks reality closely enough to compare
    against. The filtered prompt must be a fraction of it.
    """
    evidence = real_scale_evidence()
    flow_screens = screens(11)

    old = prompt_tokens(evidence, flow_screens)
    new = prompt_tokens(navigation_evidence(evidence), flow_screens)

    assert old > 13_000, "the old prompt really was this large"
    assert new < old * 0.5, f"old={old} new={new}"
    assert new < 8_000, "and comfortably smaller than synthesis"
    # Scaled onto what the provider actually measured.
    scaled = REAL_NAVIGATION_INPUT_TOKENS * new / old
    assert scaled < 8_000, f"~{scaled:.0f} tokens where the 429 saw {REAL_NAVIGATION_INPUT_TOKENS}"


def test_every_navigation_relevant_finding_is_still_available():
    """Proof the reduction loses nothing navigation could have used."""
    evidence = real_scale_evidence()
    kept = navigation_evidence(evidence)

    could_be_an_edge = [
        item for item in evidence if ClaimKind.NAVIGATION in CATEGORY_CLAIMS[item.category]
    ]
    assert [i.evidence_id for i in kept] == [i.evidence_id for i in could_be_an_edge]
    assert len(kept) == 63
    assert Counter(i.category.value for i in kept) == {
        "state_transition": 18,
        "element": 14,
        "user_action": 13,
        "screen": 8,
        "navigation": 7,
        "authorization": 3,
    }


def test_the_worst_case_is_the_old_size_and_is_understood():
    """A transcript that is *all* movement sends what it used to.

    Honest bound: the filter is a subset, so its worst case is the unfiltered
    size. Capping it instead would hide a finding from the only stage that could
    draw its edge, and the completeness gate would then demand an edge for
    something navigation never saw — a worse failure than a large prompt.
    """
    all_movement = [
        finding(f"ev_{n:04d}", "state_transition", f"step {n} advances.", [n % 150])
        for n in range(183)
    ]
    flow_screens = screens(11)

    assert len(navigation_evidence(all_movement)) == 183
    assert prompt_tokens(navigation_evidence(all_movement), flow_screens) == prompt_tokens(
        all_movement, flow_screens
    )


# --- 16/17/18. the guards ------------------------------------------------------


def test_the_150_segment_call_arithmetic_still_fits():
    settings = Settings(_env_file=None)
    source = [
        SourceSegment(
            segment_id=seg(n),
            text=f"turn {n}: " + "x" * 170,
            source_type=SourceType.TRANSCRIPT,
            ordinal=n,
        )
        for n in range(150)
    ]
    extraction = len(chunk_segments(source))

    worst = extraction * 2 + 1 + 1 + settings.transcript_max_representation_batches

    assert extraction == 10
    assert worst == 28
    assert worst <= settings.flow_max_provider_calls_per_run


def test_the_cost_and_repair_guards_are_intact():
    settings = Settings(_env_file=None)

    assert settings.llm_max_retries == 0
    assert settings.flow_repair_attempts == 0
    assert Settings.model_fields["llm_project_budget_enabled"].default is True
    assert settings.llm_project_max_cost_inr == 400.0
    assert Settings.model_fields["transcript_min_call_interval_seconds"].default == 6.0


# --- 13/14/15. token-aware pacing ---------------------------------------------
#
# The secondary defence. Request pacing could not have prevented this 429: the
# preceding minute held one request. Token pacing measures the dimension that
# was actually unusual. It is a *second* line — the primary fix is that the
# request is no longer 15k tokens — and these tests never sleep.


class FakeClock:
    """A monotonic clock and a sleep that records instead of waiting."""

    def __init__(self) -> None:
        self.now = 5_000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


def paced_service(monkeypatch, *, ceiling: int, interval: float = 0.0):
    from app.flow.service import FlowReconstructionService

    clock = FakeClock()
    service = FlowReconstructionService(
        settings=Settings(
            _env_file=None,
            transcript_min_call_interval_seconds=interval,
            transcript_max_input_tokens_per_minute=ceiling,
        )
    )
    monkeypatch.setattr("app.flow.service.time", clock)
    return service, clock


def test_token_pacing_does_nothing_while_the_window_has_room(monkeypatch):
    service, clock = paced_service(monkeypatch, ceiling=40_000)

    for _ in range(4):
        service._pace("flow_transcript_extract", estimated_input_tokens=5_000)

    assert clock.slept == [], "20,000 of 40,000 needs no wait"


def test_token_pacing_waits_when_the_next_request_would_breach_the_ceiling(monkeypatch):
    service, clock = paced_service(monkeypatch, ceiling=40_000)

    for _ in range(8):  # 40,000 exactly
        service._pace("flow_transcript_extract", estimated_input_tokens=5_000)
    assert clock.slept == []

    service._pace("flow_transcript_navigation", estimated_input_tokens=5_000)

    assert clock.slept, "the ninth request had to wait for the window to drain"
    assert clock.slept[0] == pytest.approx(60.0, abs=0.01)


def test_token_pacing_waits_only_until_enough_has_aged_out(monkeypatch):
    service, clock = paced_service(monkeypatch, ceiling=20_000)

    service._pace("flow_transcript_extract", estimated_input_tokens=10_000)
    clock.advance(50.0)
    service._pace("flow_transcript_extract", estimated_input_tokens=10_000)
    assert clock.slept == []

    # The window now holds 20,000; the first entry leaves in 10s.
    service._pace("flow_transcript_extract", estimated_input_tokens=5_000)

    assert clock.slept == [pytest.approx(10.0, abs=0.01)]


def test_a_request_larger_than_the_whole_ceiling_is_issued_rather_than_deadlocked(
    monkeypatch,
):
    """Refusing it would be worse, and shrinking it is the caller's job."""
    service, clock = paced_service(monkeypatch, ceiling=10_000)

    service._pace("flow_transcript_reconstruct", estimated_input_tokens=25_000)

    assert clock.slept == []


def test_an_old_window_entry_does_not_hold_a_call_back(monkeypatch):
    service, clock = paced_service(monkeypatch, ceiling=20_000)

    service._pace("flow_transcript_extract", estimated_input_tokens=18_000)
    clock.advance(61.0)
    service._pace("flow_transcript_extract", estimated_input_tokens=18_000)

    assert clock.slept == [], "the first entry had aged out of the window"


def test_token_pacing_is_disabled_by_zero(monkeypatch):
    service, clock = paced_service(monkeypatch, ceiling=0)

    for _ in range(20):
        service._pace("flow_transcript_extract", estimated_input_tokens=50_000)

    assert clock.slept == []


def test_token_pacing_never_touches_a_walkthrough_call(monkeypatch):
    service, clock = paced_service(monkeypatch, ceiling=1_000)

    for purpose in (
        "flow_reconstruction",
        "flow_reconstruction_stage1",
        "flow_reconstruction_stage1b",
        "flow_reconstruction_stage2",
    ):
        service._pace(purpose, estimated_input_tokens=500_000)

    assert clock.slept == []
    assert not service._input_token_window, "and nothing is even recorded for them"


def test_every_transcript_purpose_is_token_paced(monkeypatch):
    service, clock = paced_service(monkeypatch, ceiling=10_000)

    for purpose in (
        "flow_transcript_extract",
        "flow_transcript_extract_second_look",
        "flow_transcript_reconstruct",
        "flow_transcript_navigation",
        "flow_transcript_represent",
        "flow_transcript_coverage_repair",
    ):
        service._input_token_window.clear()
        clock.slept.clear()
        service._pace(purpose, estimated_input_tokens=6_000)
        service._pace(purpose, estimated_input_tokens=6_000)
        assert clock.slept, f"{purpose} is not token paced"


def test_the_six_second_request_pacing_still_behaves(monkeypatch):
    """Both dimensions at once: the interval is unchanged by the new guard."""
    service, clock = paced_service(monkeypatch, ceiling=0, interval=6.0)

    service._pace("flow_transcript_extract", estimated_input_tokens=1_000)
    assert clock.slept == []
    service._pace("flow_transcript_extract", estimated_input_tokens=1_000)
    assert clock.slept == [pytest.approx(6.0, abs=0.01)]

    clock.advance(30.0)
    service._pace("flow_transcript_extract", estimated_input_tokens=1_000)
    assert clock.slept == [pytest.approx(6.0, abs=0.01)], "a slow call waits not at all"


def test_token_pacing_is_not_a_retry(monkeypatch):
    """It changes when a call is made, never how many are made."""
    settings = Settings(_env_file=None, transcript_max_input_tokens_per_minute=40_000)

    assert settings.llm_max_retries == 0
    assert settings.flow_repair_attempts == 0


def test_the_ceiling_is_documented_as_a_margin_not_a_quota():
    """Guards the claim, because presenting it as Google's number would be wrong."""
    field = Settings.model_fields["transcript_max_input_tokens_per_minute"]

    assert field.default == 40_000
    assert "not a provider quota" in field.description
    assert "45,394" in field.description, "the measured peak it sits below"


def test_the_reduced_navigation_request_fits_the_token_ceiling_easily(monkeypatch):
    """The two defences together, on the real shape.

    After the primary fix, a synthesis-sized call and the navigation call that
    follows it both fit inside one window — which is the situation the 429
    arrived in.
    """
    service, clock = paced_service(monkeypatch, ceiling=40_000)
    evidence = real_scale_evidence()
    navigation = prompt_tokens(navigation_evidence(evidence), screens(11))

    service._pace("flow_transcript_reconstruct", estimated_input_tokens=15_478)
    service._pace("flow_transcript_navigation", estimated_input_tokens=navigation)

    assert clock.slept == [], f"synthesis + a {navigation}-token navigation call fits"
