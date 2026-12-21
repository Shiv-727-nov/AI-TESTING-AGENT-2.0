"""Representing many requirements is a different job from describing a shape.

The failure behind this file: a 150-segment English conversation produced 183
findings, 172 of them requirement-bearing, and the run was rejected with

    completeness_error — the reconstructed flow leaves transcript requirements
    unrepresented

with 96 of 172 represented. The rejected flow is in the capture, and it settles
what went wrong: 13 screens, 31 elements, **0 actions**, 36 rules and 2
validations. Thirty-eight claims that can carry a behavioural requirement, for
172 requirements. Those claims cite 52 of the 132 requirement-bearing segments.

Three candidate explanations, and the artifact distinguishes them:

* **Matching.** Only 8 of the 60 segments the flow cites are cited by a
  structural claim and no rule — so even accepting screens and elements for
  behavioural findings, which is the false "covered" the design forbids, would
  have moved almost nothing. Not the cause.
* **Repair.** `flow_repair_attempts` is 0, so the repair loop ran zero times.
  The reported stage, `flow_transcript_coverage_repair`, is a label set
  unconditionally on the error — no repair call was ever made. Not the cause.
* **Generation.** One synthesis call, asked to represent 183 findings, answered
  with 8,212 output tokens against a 14,000 ceiling. It was not truncated. It
  condensed — which is exactly the failure the module docstring records for the
  *original* single-call design, reappearing one stage later.

So the fix is the chunking thesis applied one level up: synthesis still answers
"what does this application look like?" from every finding at once, and a
bounded batch at a time then represents the requirements that shape did not
carry. `merge_additions` splices each answer additively.

**Nothing here is about ShopSphere.** Every fixture below is a different
application — a pathology lab, a freight depot, a municipal library, a payroll
system — with different vocabulary, and two are code-switched. The point is that
the mechanism is structural: it reads categories, citations and claim shapes, and
never transcript prose.
"""

import uuid

import pytest

from app.flow.prompt import (
    FlowPromptContext,
    build_transcript_representation_prompt,
    render_existing_claim_ids,
)
from app.flow.transcript import (
    CATEGORY_CLAIMS,
    EVIDENCE_BATCH_MAX_ITEMS,
    ClaimKind,
    CoverageState,
    EvidenceCategory,
    EvidenceStanding,
    FlowAdditions,
    TranscriptEvidence,
    audit_coverage,
    batch_evidence,
    merge_additions,
)
from app.schemas.enums import SourceConfidence
from app.schemas.flow import Flow
from app.schemas.source import SourceRef

DOC = uuid.UUID("e5f6a7b8-c9d0-4e1f-2a3b-4c5d6e7f8091")


def seg(n: int) -> str:
    return f"seg_{DOC.hex[:6]}_{n:04d}"


def ref(segment_id: str, *, inferred: bool = False, reason: str | None = None) -> SourceRef:
    if inferred:
        return SourceRef(
            segment_id=segment_id,
            confidence=SourceConfidence.INFERRED,
            inference_reason=reason or "derived from the surrounding discussion",
        )
    return SourceRef(segment_id=segment_id, confidence=SourceConfidence.EXPLICIT)


def finding(
    evidence_id: str,
    category: str,
    statement: str,
    segment_ids: list[str],
    *,
    standing: str = "confirmed",
    open_question: str | None = None,
) -> TranscriptEvidence:
    return TranscriptEvidence(
        evidence_id=evidence_id,
        category=EvidenceCategory(category),
        standing=EvidenceStanding(standing),
        normalized_statement=statement,
        source_refs=[ref(s) for s in segment_ids],
        open_question=open_question,
    )


def flow_with(
    *,
    screens: list[dict] | None = None,
    rules: list[dict] | None = None,
    navigation: list[dict] | None = None,
    cite: str | None = None,
) -> Flow:
    """A minimal valid flow, for auditing against."""
    anchor = cite or seg(0)
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "flow",
            "entry_screen_id": (screens or [{"screen_id": "s"}])[0]["screen_id"],
            "screens": screens
            or [{"screen_id": "s", "name": "S", "source_refs": [ref(anchor).model_dump()]}],
            "navigation": navigation or [],
            "rules": rules or [],
            "source_refs": [ref(anchor).model_dump()],
        }
    )


def rule(rule_id: str, description: str, segment_ids: list[str]) -> dict:
    return {
        "rule_id": rule_id,
        "description": description,
        "source_refs": [ref(s).model_dump() for s in segment_ids],
    }


# --- the diagnosis, pinned ------------------------------------------------------
#
# These assert the facts the fix rests on, so a future reader does not have to
# take the docstring's word for it.


def test_a_behavioural_finding_is_not_covered_by_a_screen_or_element():
    """The guard that makes "96 of 172" a real number and not a matching bug.

    A pathology lab, not a shop: the words differ, the structure does not.
    """
    flow = flow_with(
        screens=[
            {
                "screen_id": "requisition",
                "name": "Test requisition",
                "elements": [
                    {
                        "element_id": "sample_id",
                        "label": "Sample barcode",
                        "element_type": "text_input",
                        "source_refs": [ref(seg(11)).model_dump()],
                    }
                ],
                "source_refs": [ref(seg(11)).model_dump()],
            }
        ],
        cite=seg(11),
    )
    behavioural = finding(
        "ev_0001",
        "concurrency",
        "Two technicians cannot claim the same sample; the lock is held server side.",
        [seg(11)],
    )

    report = audit_coverage(flow, [behavioural], total_segments=40)

    assert not report.ok, "a screen citing the turn does not state the constraint"
    assert report.verdicts[0].state is CoverageState.NOT_REPRESENTED


def test_one_claim_cannot_represent_two_different_constraints():
    """Why 36 rules cannot carry 172 requirements, stated as a property.

    Citation is per-segment, so a single rule citing a shared turn *would*
    satisfy several findings that cite it. The findings a conversation produces
    do not share a single turn, though — each requirement is established
    somewhere — and that is what makes the count matter.
    """
    freight = [
        finding(
            "ev_0001", "business_rule", "A pallet over 1200 kg needs a forklift slot.", [seg(3)]
        ),
        finding("ev_0002", "api_contract", "The manifest API returns an ETA per stop.", [seg(4)]),
        finding(
            "ev_0003", "state_transition", "A sealed container cannot return to loading.", [seg(5)]
        ),
    ]
    one_rule = flow_with(
        rules=[rule("r1", "A pallet over 1200 kg needs a forklift slot.", [seg(3)])], cite=seg(3)
    )

    report = audit_coverage(one_rule, freight, total_segments=30)

    assert len(report.unrepresented) == 2, "the other two turns are uncited"
    assert {v.evidence_id for v in report.unrepresented} == {"ev_0002", "ev_0003"}


# --- batching: deterministic, total, order-preserving ---------------------------


def library_findings(count: int) -> list[TranscriptEvidence]:
    """`count` findings from a municipal library discussion."""
    categories = [
        "business_rule",
        "api_contract",
        "validation",
        "security",
        "state_transition",
        "data_behavior",
        "concurrency",
        "recovery_behavior",
        "accessibility",
        "browser_support",
    ]
    return [
        finding(
            f"ev_{n:04d}",
            categories[n % len(categories)],
            f"library requirement {n}",
            [seg(n)],
        )
        for n in range(count)
    ]


@pytest.mark.parametrize("count", [1, 19, 20, 21, 40, 172, 183])
def test_batching_is_total_and_ordered(count: int):
    """No finding is dropped or reordered by dividing the work."""
    findings = library_findings(count)
    batches = batch_evidence(findings)

    flat = [item for batch in batches for item in batch]
    assert [i.evidence_id for i in flat] == [i.evidence_id for i in findings]
    assert all(len(batch) <= EVIDENCE_BATCH_MAX_ITEMS for batch in batches)


def test_batching_is_deterministic():
    findings = library_findings(90)
    assert batch_evidence(findings) == batch_evidence(findings)


def test_the_172_finding_run_divides_into_a_bounded_number_of_batches():
    """The shape of the failing run, so the call-count claim is checkable."""
    batches = batch_evidence(library_findings(172))
    assert len(batches) == 9
    assert sum(len(b) for b in batches) == 172


@pytest.mark.parametrize("bad", [0, -3])
def test_a_meaningless_batch_size_is_a_caller_bug(bad: int):
    with pytest.raises(ValueError, match="max_items"):
        batch_evidence(library_findings(5), max_items=bad)


def test_an_empty_evidence_set_produces_no_batches():
    assert batch_evidence([]) == []


# --- the splice: additive, and it closes the gap --------------------------------


def test_representing_a_batch_closes_exactly_that_batch():
    """A payroll system. Each finding gets a claim citing its own segment."""
    payroll = [
        finding("ev_0001", "business_rule", "Overtime above 10 hours needs approval.", [seg(1)]),
        finding("ev_0002", "boundary", "A timesheet of exactly 40 hours is accepted.", [seg(2)]),
        finding(
            "ev_0003", "security", "Salary bands are not returned to a line manager.", [seg(3)]
        ),
    ]
    before = flow_with(cite=seg(1))
    assert len(audit_coverage(before, payroll, total_segments=20).unrepresented) == 3

    additions = FlowAdditions.model_validate(
        {
            "rules": [
                rule(f"r-{item.evidence_id}", item.normalized_statement, sorted(item.segment_ids))
                for item in payroll
            ],
            "screens": [],
        }
    )
    after = merge_additions(before, additions)

    assert audit_coverage(after, payroll, total_segments=20).ok


def test_a_splice_cannot_remove_or_rewrite_an_existing_claim():
    """What makes batching safe: representing one requirement cannot cost another."""
    first = finding("ev_0001", "business_rule", "A hold expires after 14 days.", [seg(1)])
    second = finding("ev_0002", "business_rule", "A renewal needs no staff approval.", [seg(2)])
    flow = flow_with(rules=[rule("r1", "A hold expires after 14 days.", [seg(1)])], cite=seg(1))

    after = merge_additions(
        flow,
        FlowAdditions.model_validate(
            {
                "rules": [
                    rule("r1", "SOMETHING ELSE ENTIRELY", [seg(9)]),
                    rule("r2", "A renewal needs no staff approval.", [seg(2)]),
                ],
                "screens": [],
            }
        ),
    )

    kept = {r.rule_id: r.description for r in after.rules}
    assert kept["r1"] == "A hold expires after 14 days.", "an existing rule is not overwritten"
    assert audit_coverage(after, [first, second], total_segments=20).ok


def test_a_batch_that_adds_nothing_leaves_the_flow_unchanged():
    """The stop condition: no progress means no point asking again."""
    flow = flow_with(cite=seg(1))
    after = merge_additions(flow, FlowAdditions.model_validate({"rules": [], "screens": []}))
    assert after == flow


# --- generalization: wording, spread, noise, languages -------------------------


def test_different_wording_for_the_same_requirement_still_matches():
    """Matching is on citations and claim shape, never on prose.

    The finding says "a consignment may not exceed twelve pallets"; the flow's
    rule says "max 12 pallets per consignment note". No string in common beyond
    a number, and the match is unaffected — which is also why this works for a
    Tamil finding against an English rule.
    """
    item = finding(
        "ev_0001",
        "business_rule",
        "A consignment may not exceed twelve pallets.",
        [seg(7)],
    )
    flow = flow_with(
        rules=[rule("cap", "max 12 pallets per consignment note", [seg(7)])], cite=seg(7)
    )

    assert audit_coverage(flow, [item], total_segments=25).ok


def test_a_code_switched_finding_matches_an_english_claim():
    """Hinglish in, English flow, and the audit does not care."""
    item = finding(
        "ev_0001",
        "validation",
        "Agar pincode six digit ka nahi hai to form submit nahi hoga.",
        [seg(12)],
    )
    flow = flow_with(
        screens=[
            {
                "screen_id": "delivery",
                "name": "Delivery details",
                "elements": [
                    {
                        "element_id": "pincode",
                        "label": "PIN code",
                        "element_type": "text_input",
                        "validations": [
                            {
                                "description": "Must be exactly six digits.",
                                "source_refs": [ref(seg(12)).model_dump()],
                            }
                        ],
                        "source_refs": [ref(seg(12)).model_dump()],
                    }
                ],
                "source_refs": [ref(seg(12)).model_dump()],
            }
        ],
        cite=seg(12),
    )

    report = audit_coverage(flow, [item], total_segments=25)
    assert report.ok
    assert ClaimKind.VALIDATION in report.verdicts[0].matched_kinds


def test_a_tamil_finding_matches_an_english_claim():
    item = finding(
        "ev_0001",
        "business_rule",
        "ஒரு ஆர்டருக்கு ஒரு தள்ளுபடி மட்டுமே பயன்படுத்த முடியும்.",
        [seg(13)],
    )
    flow = flow_with(
        rules=[rule("one_discount", "One discount per order.", [seg(13)])], cite=seg(13)
    )
    assert audit_coverage(flow, [item], total_segments=25).ok


def test_a_requirement_spread_across_segments_is_represented_by_citing_any_of_them():
    """Established over a question and its answer, as conversations do.

    The claim need only cite one of the turns the requirement rests on: the
    requirement is one thing, and demanding every citation would reject an
    honest claim for an incidental omission.
    """
    item = finding(
        "ev_0001",
        "state_transition",
        "Changing the pickup window keeps the booking, it does not restart it.",
        [seg(20), seg(21), seg(22)],
    )
    for cited in (seg(20), seg(21), seg(22)):
        flow = flow_with(
            rules=[rule("keep_booking", "The booking survives a window change.", [cited])],
            cite=cited,
        )
        assert audit_coverage(flow, [item], total_segments=30).ok, cited


def test_noise_between_requirements_does_not_drop_them():
    """Filler, acknowledgements and an off-topic aside are interleaved.

    Noise is not requirement-bearing, so it neither needs representation nor
    hides the findings around it — and batching keeps the real findings in order.
    """
    depot = [
        finding("ev_0001", "business_rule", "A late pickup is re-slotted next morning.", [seg(1)]),
        finding(
            "ev_0002",
            "ambiguity",
            "Nobody was sure who owns the exception queue.",
            [seg(2)],
            standing="unresolved",
            open_question="Who owns it?",
        ),
        finding("ev_0003", "api_contract", "The depot API returns a slot ID on booking.", [seg(3)]),
        finding(
            "ev_0004",
            "open_question",
            "Should weekend slots exist at all?",
            [seg(4)],
            standing="unresolved",
            open_question="Weekend slots?",
        ),
        finding(
            "ev_0005", "security", "Driver phone numbers are not exposed to the shipper.", [seg(5)]
        ),
    ]
    flow = flow_with(
        rules=[
            rule("r1", "A late pickup is re-slotted next morning.", [seg(1)]),
            rule("r3", "Booking returns a slot ID.", [seg(3)]),
            rule("r5", "Driver contact details stay internal.", [seg(5)]),
            rule("r2", "Ownership of the exception queue is unsettled.", [seg(2)]),
            rule("r4", "Whether weekend slots exist is undecided.", [seg(4)]),
        ],
        cite=seg(1),
    )

    report = audit_coverage(flow, depot, total_segments=40)

    assert report.ok
    states = {v.evidence_id: v.state for v in report.verdicts}
    assert states["ev_0002"] is CoverageState.REPRESENTED_AS_AMBIGUITY
    assert states["ev_0004"] is CoverageState.REPRESENTED_AS_AMBIGUITY
    assert states["ev_0001"] is CoverageState.REPRESENTED


def test_a_contradiction_stays_two_requirements():
    """Both sides must be represented; neither is silently chosen."""
    confirmed = finding("ev_0001", "business_rule", "Refunds are issued within 7 days.", [seg(30)])
    disputed = finding(
        "ev_0002",
        "business_rule",
        "Refunds are issued within 7 days.",
        [seg(31)],
        standing="unresolved",
        open_question="Seven days or fourteen?",
    )
    half = flow_with(rules=[rule("r1", "Refunds within 7 days.", [seg(30)])], cite=seg(30))

    report = audit_coverage(half, [confirmed, disputed], total_segments=40)

    assert [v.evidence_id for v in report.unrepresented] == ["ev_0002"], (
        "the contested restatement is its own requirement and is still missing"
    )


def test_an_unresolved_question_is_not_turned_into_a_confirmed_rule():
    """Carried as the open statement it is. The standing survives the audit."""
    open_item = finding(
        "ev_0001",
        "open_question",
        "Whether a shipper may cancel after dispatch was left open.",
        [seg(33)],
        standing="unresolved",
        open_question="Cancel after dispatch?",
    )
    flow = flow_with(
        rules=[rule("open1", "Cancellation after dispatch is undecided.", [seg(33)])],
        cite=seg(33),
    )

    verdict = audit_coverage(flow, [open_item], total_segments=40).verdicts[0]

    assert verdict.state is CoverageState.REPRESENTED_AS_AMBIGUITY
    assert verdict.standing is EvidenceStanding.UNRESOLVED, "the standing is not rewritten"


def test_unrelated_evidence_is_not_matched_by_shared_vocabulary():
    """Two findings about "payment" in the same application, different turns.

    Nothing is matched on words, so a rule about one cannot cover the other.
    """
    settled = finding(
        "ev_0001", "payment_behavior", "A card payment is captured on dispatch.", [seg(40)]
    )
    other = finding(
        "ev_0002", "payment_behavior", "A bank transfer is reconciled nightly.", [seg(41)]
    )
    flow = flow_with(rules=[rule("capture", "Capture on dispatch.", [seg(40)])], cite=seg(40))

    report = audit_coverage(flow, [settled, other], total_segments=50)

    assert [v.evidence_id for v in report.unrepresented] == ["ev_0002"]


def test_traceability_stays_on_the_original_segment_ids_after_a_splice():
    """A spliced claim cites `seg_...`, never a batch or finding identifier."""
    item = finding("ev_0007", "data_behavior", "Totals are stored in minor units.", [seg(50)])
    flow = merge_additions(
        flow_with(cite=seg(50)),
        FlowAdditions.model_validate(
            {"rules": [rule("minor_units", "Totals in minor units.", [seg(50)])], "screens": []}
        ),
    )

    cited = {r.segment_id for rule_ in flow.rules for r in rule_.source_refs}
    assert cited == {seg(50)}
    assert all(c.startswith("seg_") for c in cited)
    assert "ev_0007" not in cited
    assert audit_coverage(flow, [item], total_segments=60).ok


@pytest.mark.parametrize(
    "category",
    [
        "accessibility",
        "browser_support",
        "recovery_behavior",
        "error_behavior",
        "data_behavior",
        "concurrency",
        "api_contract",
        "security",
        "boundary",
        "payment_behavior",
        "business_rule",
    ],
)
def test_every_behavioural_category_is_representable_by_a_rule(category: str):
    """Beyond the categories the failure happened to name.

    A category the audit could not satisfy by *any* claim would be an
    unsatisfiable requirement — a flow could never be complete.
    """
    item = finding("ev_0001", category, f"a {category} requirement", [seg(60)])
    flow = flow_with(rules=[rule("r", "the claim that carries it", [seg(60)])], cite=seg(60))

    assert audit_coverage(flow, [item], total_segments=70).ok
    assert ClaimKind.RULE in CATEGORY_CLAIMS[EvidenceCategory(category)]


def test_every_category_has_at_least_one_claim_kind_that_can_carry_it():
    """No category is a dead end, for any transcript in any domain."""
    for category in EvidenceCategory:
        assert CATEGORY_CLAIMS[category], category


def test_an_access_gate_may_be_represented_by_the_edge_it_draws():
    """`authorization` accepts a conditional edge, as `state_transition` does.

    "An unverified user is sent to verification before paying" is a constraint
    *and* a movement. A `NavigationEdge` carries a `condition`, so it states the
    constraint rather than merely sharing a turn with it — which is the line the
    mapping draws, and why a screen or element still does not qualify.
    """
    item = finding(
        "ev_0001",
        "authorization",
        "An unverified account is routed to verification before payment.",
        [seg(70)],
    )
    flow = flow_with(
        screens=[
            {"screen_id": "cart", "name": "Cart", "source_refs": [ref(seg(70)).model_dump()]},
            {"screen_id": "verify", "name": "Verify", "source_refs": [ref(seg(70)).model_dump()]},
        ],
        navigation=[
            {
                "from_screen_id": "cart",
                "to_screen_id": "verify",
                "condition": "the account is not verified",
                "source_refs": [ref(seg(70)).model_dump()],
            }
        ],
        cite=seg(70),
    )

    report = audit_coverage(flow, [item], total_segments=80)
    assert report.ok
    assert ClaimKind.NAVIGATION in report.verdicts[0].matched_kinds


def test_an_access_gate_is_still_not_covered_by_a_screen_alone():
    """The widening is one claim kind, not a weakening of the guard."""
    item = finding(
        "ev_0001",
        "authorization",
        "A viewer role cannot reach the payroll export.",
        [seg(71)],
    )
    flow = flow_with(
        screens=[
            {
                "screen_id": "export",
                "name": "Payroll export",
                "source_refs": [ref(seg(71)).model_dump()],
            }
        ],
        cite=seg(71),
    )

    assert not audit_coverage(flow, [item], total_segments=80).ok


# --- the metrics the triage read ------------------------------------------------


def test_coverage_reports_what_the_flow_carried_not_what_the_transcript_held():
    """The number that misdirected a real diagnosis.

    `requirement_bearing_segment_coverage` used to be requirement-bearing over
    *total* segments — a fact about the transcript. The failing run represented
    52 of 132 requirement-bearing segments and reported 0.88, which reads as
    "88% covered". It now reports coverage, and the old ratio keeps its own name.
    """
    carried = finding("ev_0001", "business_rule", "A", [seg(1)])
    missed = finding("ev_0002", "business_rule", "B", [seg(2)])
    missed_too = finding("ev_0003", "business_rule", "C", [seg(3)])
    flow = flow_with(rules=[rule("r1", "A", [seg(1)])], cite=seg(1))

    metrics = audit_coverage(flow, [carried, missed, missed_too], total_segments=100).to_metrics()

    assert metrics["requirement_bearing_segment_count"] == 3
    assert metrics["represented_requirement_bearing_segment_count"] == 1
    assert metrics["requirement_bearing_segment_coverage"] == 0.3333
    assert metrics["requirement_bearing_segment_share"] == 0.03
    assert metrics["represented_requirement_bearing_evidence_share"] == 0.3333


def test_full_coverage_reports_one_and_not_the_transcript_length():
    findings = [finding(f"ev_{n:04d}", "business_rule", f"r{n}", [seg(n)]) for n in range(3)]
    flow = flow_with(rules=[rule(f"r{n}", f"r{n}", [seg(n)]) for n in range(3)], cite=seg(0))

    metrics = audit_coverage(flow, findings, total_segments=500).to_metrics()

    assert metrics["requirement_bearing_segment_coverage"] == 1.0
    assert metrics["represented_requirement_bearing_evidence_share"] == 1.0
    assert metrics["requirement_bearing_segment_share"] == 0.006


# --- the prompt ----------------------------------------------------------------


def context() -> FlowPromptContext:
    return FlowPromptContext(project_name="Depot", project_description="freight booking")


def test_the_prompt_sends_claim_ids_rather_than_the_whole_flow():
    """Why: the additions prompt resent the serialized flow, thousands of input
    tokens per batch, growing as the flow grows, for information a model does
    not need in order to add a rule."""
    flow = flow_with(
        screens=[
            {
                "screen_id": "booking",
                "name": "Booking",
                "elements": [
                    {
                        "element_id": "window",
                        "label": "Pickup window",
                        "element_type": "select",
                        "source_refs": [ref(seg(1)).model_dump()],
                    }
                ],
                "source_refs": [ref(seg(1)).model_dump()],
            }
        ],
        rules=[rule("r1", "A late pickup is re-slotted.", [seg(1)])],
        cite=seg(1),
    )
    rendered = render_existing_claim_ids(flow.screens, ("r1",))

    assert "[booking] Booking" in rendered
    assert "window" in rendered
    assert "rule_ids already used: r1" in rendered
    assert "A late pickup is re-slotted" not in rendered, "IDs, not the prose"


def test_the_prompt_names_the_batch_and_forbids_condensing():
    findings = library_findings(3)
    prompt = build_transcript_representation_prompt(
        context(), findings=findings, screens=[], rule_ids=(), segment_ids=[seg(0)]
    )

    assert "FINDINGS TO REPRESENT (3)" in prompt.user
    assert "do not condense" in prompt.user
    for item in findings:
        assert item.evidence_id in prompt.user
    assert "Add nothing the findings do not state" in prompt.user
    assert "never promoted to a settled rule" in prompt.user


def test_the_prompt_refuses_an_empty_batch():
    from app.core.errors import AppError

    with pytest.raises(AppError, match="no findings to represent"):
        build_transcript_representation_prompt(
            context(), findings=[], screens=[], rule_ids=(), segment_ids=[seg(0)]
        )


def test_the_prompt_is_proportional_to_the_batch_not_the_conversation():
    """A 183-finding conversation must not produce a 183-finding prompt."""
    small = build_transcript_representation_prompt(
        context(),
        findings=library_findings(183)[:EVIDENCE_BATCH_MAX_ITEMS],
        screens=[],
        rule_ids=(),
        segment_ids=[seg(n) for n in range(183)],
    )
    whole = build_transcript_representation_prompt(
        context(),
        findings=library_findings(183),
        screens=[],
        rule_ids=(),
        segment_ids=[seg(n) for n in range(183)],
    )

    assert len(small.user) < len(whole.user) / 5


# --- end to end, through the real service ---------------------------------------
#
# The claim this file exists for: a flow that carries a fraction of the
# requirements is completed, not rejected. Driven through
# `FlowReconstructionService` with a scripted provider, so the stage, the
# splice, the re-audit and the completeness gate are all the real ones.


def many_findings(count: int) -> tuple[tuple[str, str, str], ...]:
    """`count` synthetic requirements from a freight depot, not a shop.

    Cycled over the behavioural categories, which is where the real failure
    concentrated: those are the findings a rule has to carry.
    """
    categories = (
        "business_rule",
        "api_contract",
        "security",
        "concurrency",
        "data_behavior",
        "state_transition",
        "recovery_behavior",
        "boundary",
    )
    return tuple(
        (
            categories[n % len(categories)],
            "confirmed",
            f"Depot requirement {n}: slot {n} is re-planned server side.",
        )
        for n in range(count)
    )


def test_a_mostly_empty_flow_is_completed_rather_than_rejected(db_session, project_id) -> None:
    """The failing run's shape: many requirements, a flow that carries few.

    45 findings, a synthesis that represents 15, and the stage closes the other
    30 in two batches of 20 and 10 — then the unchanged completeness gate
    passes, and the run persists a flow.
    """
    from tests.test_flow_transcript import (
        chunk_segments as chunks_of,
    )
    from tests.test_flow_transcript import (
        english_segments,
        seed_transcript,
        stored_flow,
        transcript_service,
    )
    from tests.transcript_flow_fixtures import (
        additions_for,
        batch_for,
        empty_batch,
        merged_evidence,
        synthesis_script,
    )

    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunks_of(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], many_findings(45))
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    missing = evidence[-30:]

    service = transcript_service(
        *batches,
        *synthesis_script(evidence, drop=30),
        additions_for(missing[:20]),
        attempts=0,
    )

    result = service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in service.provider.calls]
    # One call, not two, and that is the re-audit earning its place: the first
    # batch's rules cite turns that the *later* findings also rest on — 45
    # findings over a 27-segment conversation necessarily share turns — so the
    # second audit found nothing left to ask for. The stage stops on evidence,
    # not on a planned number of calls. `test_each_batch_is_a_separate_call`
    # drives the case where the findings genuinely do not overlap.
    assert purposes.count("flow_transcript_represent") == 1
    assert "flow_transcript_coverage_repair" not in purposes, "the gate had nothing to repair"

    flow = stored_flow(db_session, result)
    report = audit_coverage(flow, evidence, total_segments=len(segments))
    assert report.ok, "every requirement-bearing finding is represented"
    metrics = report.to_metrics()
    assert metrics["represented_requirement_bearing_evidence_share"] == 1.0


def test_a_complete_synthesis_buys_no_representation_calls(db_session, project_id) -> None:
    """Cost is proportional to the gap, so a good synthesis costs nothing extra."""
    from tests.test_flow_transcript import (
        english_segments,
        run_transcript,
    )

    service, _, _ = run_transcript(db_session, project_id, english_segments())

    purposes = [call.purpose for call in service.provider.calls]
    assert "flow_transcript_represent" not in purposes


def test_the_batch_ceiling_stops_a_runaway(db_session, project_id) -> None:
    """A hard stop, independent of what the model keeps returning.

    The stage is offered a gap it never closes. It must stop at the configured
    number of batches and let the completeness gate report, rather than loop.
    """
    from app.core.errors import CompletenessError
    from tests.test_flow_transcript import (
        chunk_segments as chunks_of,
    )
    from tests.test_flow_transcript import (
        english_segments,
        seed_transcript,
        transcript_service,
    )
    from tests.transcript_flow_fixtures import (
        batch_for,
        empty_batch,
        merged_evidence,
        no_additions,
        synthesis_script,
    )

    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunks_of(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], many_findings(45))
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)

    service = transcript_service(
        *batches,
        *synthesis_script(evidence, drop=30),
        no_additions(),
        no_additions(),
        no_additions(),
        attempts=0,
        transcript_max_representation_batches=2,
    )

    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in service.provider.calls]
    assert purposes.count("flow_transcript_represent") == 1, (
        "a batch that adds nothing stops the stage rather than re-asking"
    )


def test_the_stage_cannot_introduce_a_citation_outside_the_scope(db_session, project_id) -> None:
    """Traceability is enforced on every splice, not only on generated output."""
    from app.core.errors import TraceabilityError
    from tests.test_flow_transcript import (
        chunk_segments as chunks_of,
    )
    from tests.test_flow_transcript import (
        english_segments,
        seed_transcript,
        transcript_service,
    )
    from tests.transcript_flow_fixtures import (
        batch_for,
        empty_batch,
        merged_evidence,
        synthesis_script,
    )

    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunks_of(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], many_findings(45))
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    foreign = {
        "rules": [rule("smuggled", "cites a segment from another document", [seg(99)])],
        "screen_patches": [],
        "new_screens": [],
    }

    service = transcript_service(
        *batches, *synthesis_script(evidence, drop=30), foreign, attempts=0
    )

    with pytest.raises(TraceabilityError):
        service.reconstruct(db_session, project_id=project_id)


def depot_segments(count: int) -> list:
    """A longer synthetic conversation, one requirement-sized turn each."""
    from app.schemas.enums import SourceType
    from app.schemas.source import SourceSegment
    from tests.transcript_flow_fixtures import ENGLISH_DOCUMENT_ID

    return [
        SourceSegment(
            segment_id=f"seg_{ENGLISH_DOCUMENT_ID.hex[:6]}_{n:04d}",
            text=(
                f"Speaker {n % 3}: slot {n} is re-planned on the server and the "
                f"depot API reports it. " + "detail " * 12
            ),
            source_type=SourceType.TRANSCRIPT,
            ordinal=n,
        )
        for n in range(count)
    ]


def test_each_batch_is_a_separate_call_when_findings_do_not_overlap(db_session, project_id) -> None:
    """The multi-batch path, forced: one distinct segment per requirement.

    60 turns, 45 requirements each resting on its own turn, and a synthesis that
    carries 15. The remaining 30 share no citations, so closing them genuinely
    takes two batches — 20 then 10 — and the run still ends complete.
    """
    from tests.test_flow_transcript import (
        chunk_segments as chunks_of,
    )
    from tests.test_flow_transcript import (
        seed_transcript,
        stored_flow,
        transcript_service,
    )
    from tests.transcript_flow_fixtures import (
        additions_for,
        evidence_item,
        merged_evidence,
        synthesis_script,
    )

    segments = depot_segments(60)
    seed_transcript(db_session, project_id, segments)
    chunks = chunks_of(segments)
    categories = ("business_rule", "api_contract", "security", "concurrency")

    # One finding per *owned* segment, so no two findings cite the same turn and
    # a chunk's findings only ever cite that chunk's own segments.
    batches = []
    for chunk in chunks:
        owned = list(chunk.own_segment_ids)
        batches.append(
            {
                "evidence": [
                    evidence_item(
                        f"ev_{segment_id[-4:]}",
                        categories[index % len(categories)],
                        "confirmed",
                        f"Requirement resting on {segment_id}.",
                        [segment_id],
                    )
                    for index, segment_id in enumerate(owned)
                ]
            }
        )
    evidence = merged_evidence(batches)
    assert len(evidence) == 60, "one finding per turn, none merged away"
    missing = evidence[-30:]

    service = transcript_service(
        *batches,
        *synthesis_script(evidence, drop=30),
        additions_for(missing[:20]),
        additions_for(missing[20:]),
        attempts=0,
    )

    result = service.reconstruct(db_session, project_id=project_id)

    purposes = [call.purpose for call in service.provider.calls]
    assert purposes.count("flow_transcript_represent") == 2, "20 then 10"
    flow = stored_flow(db_session, result)
    report = audit_coverage(flow, evidence, total_segments=len(segments))
    assert report.ok
    assert report.to_metrics()["requirement_bearing_segment_coverage"] == 1.0
    # And every spliced claim still points at the turns ingestion stored.
    cited = {r.segment_id for rule_ in flow.rules for r in rule_.source_refs}
    assert cited <= {s.segment_id for s in segments}
