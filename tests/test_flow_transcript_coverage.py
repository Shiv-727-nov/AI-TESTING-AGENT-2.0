"""A structural requirement is represented however the flow models it.

Pinned on a real failure, and on a premise that turned out to be wrong. A
27-segment English run was rejected with:

    completeness_error — the reconstructed flow leaves transcript requirements
    unrepresented
      ev_0018 (navigation, confirmed): seg_3baa5a_0017, seg_3baa5a_0018

Those two segments are the **coupon** discussion, not registration:

    seg_3baa5a_0017  "Ravi - QA Lead Now coupon behavior. Maya - Frontend Developer"
    seg_3baa5a_0018  "A coupon is entered on the review page. The API validates
                      it and returns the discount. Neha - QA Tester Can two
                      coupons be applied?"

"A coupon is entered on the review page" is a control on a screen — `element`.
The previous run's capture proves the extractor knows that: the *same two
segments* came back as

    {"evidence_id": "19", "category": "element",
     "normalized_statement": "Coupon codes are entered on the order review page."}

and on the next attempt as `navigation`. The label is a judgement made under
load, and it moved.

Everything downstream then behaved correctly. Stage A modelled the coupon field
as an element on the review screen, citing both segments. Stage B declined to
invent an edge, because there is no movement. The audit demanded one of
`{navigation, action, rule}` for a `navigation` finding, refused the element,
and failed the run. The requirement *was* represented; only the label disagreed.

So among the four structural categories the flow is entitled to its own
modelling choice, and the audit asks whether a claim about structure carries the
statement. The guard that matters is untouched: a behavioural finding is still
satisfied only by a rule.

No provider is called and no key is read.
"""

import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.core.errors import CompletenessError
from app.flow.prompt import (
    TRANSCRIPT_EXTRACTION_PROMPT_VERSION,
    TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT,
)
from app.flow.transcript import (
    CATEGORY_CLAIMS,
    CATEGORY_PRIMARY_CLAIM,
    ClaimKind,
    CoverageState,
    EvidenceCategory,
    TranscriptEvidenceBatch,
    audit_coverage,
    merge_evidence,
)
from app.schemas.flow import Flow
from tests.test_flow_transcript import (
    chunk_segments,
    english_segments,
    seed_transcript,
    stored_flow,
    transcript_service,
)
from tests.transcript_flow_fixtures import (
    ENGLISH_FINDINGS,
    batch_for,
    draft_for,
    empty_batch,
    evidence_item,
    merged_evidence,
    navigation_for,
    no_additions,
    ref,
)

# --- the exact case -----------------------------------------------------------------

SEG_TOPIC_HANDOFF = "seg_3baa5a_0017"
SEG_COUPON_ENTRY = "seg_3baa5a_0018"

#: What the segments actually say, so the test documents its own premise.
SEGMENT_TEXT: dict[str, str] = {
    SEG_TOPIC_HANDOFF: "Ravi - QA Lead Now coupon behavior. Maya - Frontend Developer",
    SEG_COUPON_ENTRY: (
        "A coupon is entered on the review page. The API validates it and returns "
        "the discount. Neha - QA Tester Can two coupons be applied?"
    ),
}

COUPON_STATEMENT = "Coupon codes are entered on the order review page."


def coupon_finding(category: str, evidence_id: str = "ev_0018") -> dict[str, Any]:
    """The real finding, under whichever category the extractor happened to pick."""
    item = evidence_item(evidence_id, category, "confirmed", COUPON_STATEMENT, [SEG_COUPON_ENTRY])
    item["source_refs"] = [
        {
            "segment_id": SEG_TOPIC_HANDOFF,
            "confidence": "inferred",
            "inference_reason": (
                f"The topic is opened in {SEG_TOPIC_HANDOFF} and answered in {SEG_COUPON_ENTRY}."
            ),
        },
        ref(SEG_COUPON_ENTRY),
    ]
    return item


def flow_with_the_coupon_as_an_element() -> Flow:
    """What Stage A actually produced: an element on the review screen.

    Both segments cited, which is the honest representation and the one the
    audit refused.
    """
    refs = [ref(SEG_TOPIC_HANDOFF), ref(SEG_COUPON_ENTRY)]
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "ShopSphere Flow",
            "entry_screen_id": "checkout-review",
            "screens": [
                {
                    "screen_id": "checkout-review",
                    "name": "Checkout: Review Order",
                    "elements": [
                        {
                            "element_id": "coupon-code",
                            "label": "Coupon code",
                            "element_type": "text_input",
                            "source_refs": refs,
                        }
                    ],
                    "source_refs": [ref(SEG_COUPON_ENTRY)],
                }
            ],
            "navigation": [],
            "rules": [],
            "source_refs": [ref(SEG_COUPON_ENTRY)],
        }
    )


def one_finding(category: str) -> list[Any]:
    return merge_evidence(
        [TranscriptEvidenceBatch.model_validate({"evidence": [coupon_finding(category)]})]
    )


# --- 1. the premise -----------------------------------------------------------------


def test_the_segments_describe_a_control_not_a_movement() -> None:
    """Documented here because the diagnosis turned on reading them.

    Neither segment describes moving between screens. One is a speaker changing
    the subject; the other says where a control lives.
    """
    assert "entered on the review page" in SEGMENT_TEXT[SEG_COUPON_ENTRY]
    assert "Now coupon behavior" in SEGMENT_TEXT[SEG_TOPIC_HANDOFF]
    for text in SEGMENT_TEXT.values():
        assert "redirect" not in text.lower()
        assert "takes the user to" not in text.lower()


# --- 2. the regression --------------------------------------------------------------


def test_the_coupon_element_represents_the_finding_whichever_label_it_carried() -> None:
    """The exact failure: `navigation` label, element representation, now accepted.

    Parametrised over both labels the extractor produced for these two segments
    across consecutive runs, because the flow is the same either way.
    """
    flow = flow_with_the_coupon_as_an_element()

    for category in ("navigation", "element", "screen", "user_action"):
        report = audit_coverage(flow, one_finding(category), total_segments=27)

        assert report.ok, f"{category} finding must be represented by the element"
        verdict = report.verdicts[0]
        assert verdict.state is CoverageState.REPRESENTED
        assert ClaimKind.ELEMENT in verdict.matched_kinds


def test_the_label_disagreement_is_reported_not_silent() -> None:
    """Accepted, and counted — so a drift in classification quality is visible."""
    flow = flow_with_the_coupon_as_an_element()

    mislabelled = audit_coverage(flow, one_finding("navigation"), total_segments=27)
    correct = audit_coverage(flow, one_finding("element"), total_segments=27)

    assert mislabelled.verdicts[0].matched_by_other_kind is True
    assert mislabelled.to_metrics()["represented_by_another_claim_kind_count"] == 1
    assert correct.verdicts[0].matched_by_other_kind is False
    assert correct.to_metrics()["represented_by_another_claim_kind_count"] == 0


def test_the_citations_are_preserved_on_the_representing_claim() -> None:
    """Traceability is the point: both segments are still cited."""
    flow = flow_with_the_coupon_as_an_element()
    element = flow.screens[0].elements[0]

    assert [r.segment_id for r in element.source_refs] == [
        SEG_TOPIC_HANDOFF,
        SEG_COUPON_ENTRY,
    ]
    report = audit_coverage(flow, one_finding("navigation"), total_segments=27)
    assert set(report.verdicts[0].segment_ids) == {SEG_TOPIC_HANDOFF, SEG_COUPON_ENTRY}


def test_no_fake_representation_is_introduced() -> None:
    """A finding nothing cites is still unrepresented, label notwithstanding."""
    flow = flow_with_the_coupon_as_an_element()
    elsewhere = merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {
                    "evidence": [
                        evidence_item(
                            "ev_0099",
                            "navigation",
                            "confirmed",
                            "Submitting the address opens the delivery step.",
                            ["seg_3baa5a_0005"],
                        )
                    ]
                }
            )
        ]
    )

    report = audit_coverage(flow, elsewhere, total_segments=27)

    assert not report.ok, "nothing in the flow cites that segment"
    assert report.verdicts[0].state is CoverageState.NOT_REPRESENTED
    assert report.verdicts[0].matched_kinds == ()
    assert report.verdicts[0].matched_by_other_kind is False


# --- 3. the guard that must not move ------------------------------------------------


@pytest.mark.parametrize(
    "category",
    [
        "payment_behavior",
        "security",
        "api_contract",
        "authorization",
        "concurrency",
        "data_behavior",
        "business_rule",
        "boundary",
        "recovery_behavior",
        "accessibility",
        "browser_support",
        "error_behavior",
        "state_transition",
    ],
)
def test_a_behavioural_finding_is_still_satisfied_only_by_a_rule(category: str) -> None:
    """The false positive the mapping exists to prevent, still prevented.

    An element citing the same turn must not stand in for a payment or security
    behaviour. Widening the structural categories must not have touched this.
    """
    flow = flow_with_the_coupon_as_an_element()

    report = audit_coverage(flow, one_finding(category), total_segments=27)

    assert not report.ok, f"{category} must not be covered by an element"
    assert report.verdicts[0].state is CoverageState.NOT_REPRESENTED


def test_behavioural_categories_accept_only_constraint_claims() -> None:
    """Asserted on the mapping directly, so the intent is pinned.

    A behavioural finding is carried by a claim that *states a constraint* — a
    rule, or a validation, which is the same statement pinned to the control it
    constrains. Never by a screen, element, action or navigation edge that
    merely cites the same turn.
    """
    constraint = frozenset({ClaimKind.RULE, ClaimKind.VALIDATION})
    structural_only = {ClaimKind.SCREEN, ClaimKind.ELEMENT, ClaimKind.ACTION}

    for category in EvidenceCategory:
        accepted = CATEGORY_CLAIMS[category]
        if category in (
            EvidenceCategory.SCREEN,
            EvidenceCategory.ELEMENT,
            EvidenceCategory.USER_ACTION,
            EvidenceCategory.NAVIGATION,
            EvidenceCategory.VALIDATION,
        ):
            continue
        # Two categories also accept the edge they can legitimately be drawn
        # as: a transition between screens, and an access gate that sends a user
        # somewhere else. A `NavigationEdge` carries a `condition`, so it states
        # the constraint rather than merely sharing a turn with it.
        if category in (
            EvidenceCategory.STATE_TRANSITION,
            EvidenceCategory.AUTHORIZATION,
        ):
            assert accepted == constraint | {ClaimKind.NAVIGATION}
            assert not accepted & structural_only, category
            continue
        assert accepted == constraint, category
        assert not accepted & structural_only, category


def test_a_rule_still_represents_a_behavioural_finding() -> None:
    """And the accepted direction keeps working."""
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "entry_screen_id": "s",
            "screens": [{"screen_id": "s", "name": "S", "source_refs": [ref(SEG_COUPON_ENTRY)]}],
            "rules": [
                {
                    "rule_id": "one-coupon",
                    "description": "Only one promotional coupon per order.",
                    "source_refs": [ref(SEG_COUPON_ENTRY)],
                }
            ],
            "source_refs": [ref(SEG_COUPON_ENTRY)],
        }
    )

    report = audit_coverage(flow, one_finding("business_rule"), total_segments=27)

    assert report.ok
    assert report.verdicts[0].matched_kinds == (ClaimKind.RULE,)


def test_every_category_names_a_primary_kind_or_is_behavioural() -> None:
    """`CATEGORY_PRIMARY_CLAIM` is reporting-only and must stay consistent."""
    for category, kind in CATEGORY_PRIMARY_CLAIM.items():
        assert kind in CATEGORY_CLAIMS[category], category


# --- 4. the prompt, at the earliest incorrect layer ---------------------------------


def test_the_prompt_defines_navigation_as_a_movement_only() -> None:
    """The label slip is addressed where it happens, not only tolerated."""
    prompt = TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT

    assert TRANSCRIPT_EXTRACTION_PROMPT_VERSION >= 4
    assert "movement from one screen to another" in prompt
    # The exact confusion, named with the exact sentence that caused it.
    assert "A coupon is entered on the review page." in prompt
    assert "now coupon behaviour" in prompt


def test_the_prompt_says_a_topic_change_is_not_a_finding() -> None:
    prompt = TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT

    assert "meeting management and not a finding at all" in prompt


# --- 5. the whole path, offline -----------------------------------------------------


def transcript_run(
    db_session: Session, project_id: uuid.UUID, *, category: str
) -> tuple[Any, list[Any]]:
    """Extraction -> reconstruction -> navigation -> coverage, end to end.

    The coupon finding is appended to a batch that already cites every segment of
    its chunk, so no second look fires and the scripted responses stay aligned
    with the calls the service makes.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    first_ids = [s.segment_id for s in chunks[0].segments]

    coupon = coupon_finding(category)
    coupon["source_refs"] = [ref(first_ids[0]), ref(first_ids[1])]
    first_batch = batch_for(first_ids, ENGLISH_FINDINGS[:3])
    first_batch["evidence"].append(coupon)
    batches = [first_batch if index == 0 else empty_batch() for index, _ in enumerate(chunks)]
    evidence = merged_evidence(batches)
    service = transcript_service(*batches, draft_for(evidence), navigation_for(), attempts=0)
    result = service.reconstruct(db_session, project_id=project_id)
    return result, evidence


@pytest.mark.parametrize("category", ["navigation", "element"])
def test_the_full_path_completes_under_either_label(
    db_session: Session, project_id: uuid.UUID, category: str
) -> None:
    """The regression end to end: the run no longer fails on the label."""
    result, evidence = transcript_run(db_session, project_id, category=category)

    assert result.traceability.ok is True
    flow = stored_flow(db_session, result)
    report = audit_coverage(flow, evidence, total_segments=27)
    assert report.ok, [v.to_dict() for v in report.unrepresented]
    cited = {r.segment_id for r in flow.iter_source_refs()}
    assert cited, "citations survive the whole path"


def test_a_genuinely_missing_requirement_still_fails_the_run(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Completeness is not weakened: a dropped requirement still aborts.

    The flow is scripted short of one finding, with repair disabled, so the
    failure propagates exactly as it did for the real run.
    """
    from tests.transcript_flow_fixtures import synthesis_script

    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:4])
        if index == 0
        else empty_batch()
        for index, chunk in enumerate(chunks)
    ]
    evidence = merged_evidence(batches)
    # The representation stage runs before the gate and is offered the gap;
    # it declines, which is what leaves the requirement genuinely missing.
    service = transcript_service(
        *batches, *synthesis_script(evidence, drop=2), no_additions(), attempts=0
    )

    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    assert "leaves transcript requirements unrepresented" in exc.value.message
    assert exc.value.details["unresolved_evidence_unit_count"] >= 1
    assert exc.value.problems


# --- 5. the navigation gap: real, and deliberately not closed here -----------------
#
# `CATEGORY_CLAIMS[NAVIGATION]` is the whole structural set, so a *confirmed*
# navigation finding counts as represented when any structural claim cites its
# segments — including a screen, with the flow holding no edges at all. An
# explicitly stated transition can therefore pass completeness without being
# represented as a transition.
#
# That is a genuine limitation and it is **not** tightened, because requiring a
# `ClaimKind.NAVIGATION` claim for confirmed navigation findings is precisely
# what this module's opening failure was: `ev_0018 (navigation, confirmed)` was
# the coupon discussion, and the extractor labelled the same two segments
# `navigation` on one run and `element` on the next. Making the label
# load-bearing rejects correct flows — the tests above are the proof, and the
# pagination rule in `tests/test_flow_transcript.py` is a second one.
#
# Closing it safely needs the evidence to carry the transition it requires:
# `TranscriptEvidence` holds `category`, `standing`, `normalized_statement` and
# `source_refs`, and no structured endpoints. With a `from`/`to` pair the audit
# could ask "is *this* edge present?" without trusting the label or reading the
# prose, which is the language-dependence `audit_coverage` must not take on.
# That is an evidence-schema change, not a rule change.
#
# These three tests pin the behaviour so the gap is explicit rather than
# forgotten, and so that anyone tightening the rule meets the reason first.


def navigation_finding(standing: str = "confirmed") -> list[Any]:
    """A confirmed finding that really does describe a movement."""
    return merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {
                    "evidence": [
                        evidence_item(
                            "ev_nav",
                            "navigation",
                            standing,
                            "Submitting the login form opens the dashboard.",
                            [SEG_COUPON_ENTRY],
                        )
                    ]
                }
            )
        ]
    )


def two_screen_flow(navigation: list[dict[str, Any]]) -> Flow:
    """Two screens and one action, so a real edge is expressible."""
    refs = [ref(SEG_COUPON_ENTRY)]
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Login flow",
            "entry_screen_id": "login",
            "screens": [
                {
                    "screen_id": "login",
                    "name": "Login",
                    "actions": [
                        {
                            "action_id": "submit-login",
                            "description": "Submit the credentials",
                            "source_refs": refs,
                        }
                    ],
                    "source_refs": refs,
                },
                {"screen_id": "dashboard", "name": "Dashboard", "source_refs": refs},
            ],
            "navigation": navigation,
            "rules": [],
            "source_refs": refs,
        }
    )


def test_a_valid_transition_is_represented_by_the_edge_that_carries_it() -> None:
    """The case that works: an edge citing the finding represents it as navigation."""
    edge = {
        "from_screen_id": "login",
        "to_screen_id": "dashboard",
        "action_id": "submit-login",
        "source_refs": [ref(SEG_COUPON_ENTRY)],
    }

    report = audit_coverage(two_screen_flow([edge]), navigation_finding(), total_segments=27)

    assert report.ok
    verdict = report.verdicts[0]
    assert verdict.state is CoverageState.REPRESENTED
    assert ClaimKind.NAVIGATION in verdict.matched_kinds, "carried as a transition"


def test_an_edge_cannot_be_drawn_to_a_screen_the_flow_never_declared() -> None:
    """The endpoint half, enforced by the contract rather than by the audit.

    A transition needs two screens. An edge naming one the flow does not
    declare is refused by `Flow`'s own cross-reference rules, so the audit
    never sees it — which is why a missing endpoint screen cannot produce a
    quietly-unrepresented edge. It produces no flow at all.
    """
    with pytest.raises(Exception):  # noqa: B017 - pydantic chooses the type
        two_screen_flow(
            [
                {
                    "from_screen_id": "login",
                    "to_screen_id": "screen-that-was-never-declared",
                    "action_id": "submit-login",
                    "source_refs": [ref(SEG_COUPON_ENTRY)],
                }
            ]
        )


def test_an_explicit_transition_with_no_edge_still_passes_the_audit() -> None:
    """The gap, pinned. **This asserts a known limitation, not a desired rule.**

    The flow holds no navigation at all; the finding is satisfied by the screen
    that cites the same segment. If a future change makes this fail, read the
    module header first: the same tightening rejected the coupon finding on a
    real run, because the category is the extractor's guess and not a fact
    about the source.
    """
    report = audit_coverage(two_screen_flow([]), navigation_finding(), total_segments=27)

    assert report.ok, "the limitation: no edge, and the audit is satisfied"
    verdict = report.verdicts[0]
    assert verdict.state is CoverageState.REPRESENTED
    assert ClaimKind.NAVIGATION not in verdict.matched_kinds, "nothing carried it"
    assert ClaimKind.SCREEN in verdict.matched_kinds, "a screen stood in for it"
    # The verdict still records what did and did not carry it, so a reviewer
    # reading the coverage metrics can see the substitution.
    assert verdict.category is EvidenceCategory.NAVIGATION


# --- 6. the advisory diagnostic for the navigation gap ----------------------------
#
# The gap in section 5 cannot be closed in the coverage rule without rejecting
# correct flows. It can be *counted*, which costs nothing: the verdict already
# records the category, the standing and the kinds that matched, so naming the
# substitutions needs no new input and no new judgement.
#
# Reported under `navigation_represented_structurally_not_by_edge` in
# `CoverageReport.to_metrics()`, which is what reaches
# `processing_runs.input_summary["transcript_coverage"]`. Advisory only: `ok`,
# `unrepresented` and every existing metric are untouched.

DIAGNOSTIC = "navigation_represented_structurally_not_by_edge"


def test_the_diagnostic_names_a_confirmed_navigation_finding_carried_by_a_screen() -> None:
    """Structural substitution is visible, with enough detail to investigate."""
    report = audit_coverage(two_screen_flow([]), navigation_finding(), total_segments=27)
    metrics = report.to_metrics()

    assert metrics[f"{DIAGNOSTIC}_count"] == 1
    (item,) = metrics[DIAGNOSTIC]
    # `merge_evidence` assigns its own evidence ids, so the identity a reviewer
    # follows is the segments, not the id the fixture passed in.
    assert item["evidence_id"], "the finding is addressable"
    assert item["segment_ids"] == [SEG_COUPON_ENTRY]
    assert item["category"] == "navigation"
    assert item["standing"] == "confirmed"
    assert "screen" in item["matched_kinds"], "what stood in for the edge"
    assert "navigation" not in item["matched_kinds"]


def test_the_diagnostic_is_absent_when_an_edge_carries_the_finding() -> None:
    """A real transition is not a substitution."""
    edge = {
        "from_screen_id": "login",
        "to_screen_id": "dashboard",
        "action_id": "submit-login",
        "source_refs": [ref(SEG_COUPON_ENTRY)],
    }

    metrics = audit_coverage(
        two_screen_flow([edge]), navigation_finding(), total_segments=27
    ).to_metrics()

    assert metrics[f"{DIAGNOSTIC}_count"] == 0
    assert metrics[DIAGNOSTIC] == []


def test_the_diagnostic_changes_no_verdict_and_no_gate() -> None:
    """Advisory means advisory: `ok` and the existing metrics do not move."""
    without = audit_coverage(two_screen_flow([]), navigation_finding(), total_segments=27)

    assert without.ok is True, "the gate is unchanged"
    assert without.unrepresented == ()
    assert all(v.state is CoverageState.REPRESENTED for v in without.verdicts)
    metrics = without.to_metrics()
    assert metrics["unresolved_evidence_unit_count"] == 0
    assert metrics["represented_evidence_unit_count"] == 1


def test_the_coupon_control_is_surfaced_for_review_and_not_rejected() -> None:
    """The case that proves the diagnostic must not be a gate.

    `ev_0018` was the coupon *control*, labelled `navigation` by one run and
    `element` by the next. It appears in the diagnostic — a reviewer should see
    it — and the run still passes, because an element is the honest
    representation and demanding an edge is what rejected a correct flow.
    """
    report = audit_coverage(
        flow_with_the_coupon_as_an_element(), one_finding("navigation"), total_segments=27
    )
    metrics = report.to_metrics()

    assert report.ok, "not rejected"
    assert metrics[f"{DIAGNOSTIC}_count"] == 1
    (item,) = metrics[DIAGNOSTIC]
    # The review screen cites the same segment, so both kinds are reported —
    # which is what a reviewer needs: every claim that stood in, not one.
    assert item["matched_kinds"] == ["screen", "element"]
    assert "navigation" not in item["matched_kinds"]


def test_the_same_coupon_finding_under_its_other_label_is_not_flagged() -> None:
    """The diagnostic is about the navigation category, not about the segments.

    Relabelled `element`, the identical finding and flow produce no entry —
    which is the point: this measures a category/claim mismatch, and makes no
    claim about what the source says.
    """
    metrics = audit_coverage(
        flow_with_the_coupon_as_an_element(), one_finding("element"), total_segments=27
    ).to_metrics()

    assert metrics[f"{DIAGNOSTIC}_count"] == 0


def test_an_unresolved_navigation_finding_is_not_flagged() -> None:
    """A conversation that never settled the transition is honestly a screen."""
    metrics = audit_coverage(
        two_screen_flow([]), navigation_finding(standing="unresolved"), total_segments=27
    ).to_metrics()

    assert metrics[f"{DIAGNOSTIC}_count"] == 0


@pytest.mark.parametrize(
    "statement",
    [
        "Search results are paginated at twenty products per page.",
        "No countdown is shown while the account is locked.",
    ],
)
def test_the_page_size_and_affordance_cases_still_pass(statement: str) -> None:
    """The second documented reason the diagnostic cannot be a gate.

    There is no edge to draw for a page size or for the absence of a
    countdown. A rule is the honest representation; the finding is surfaced and
    the run passes.
    """
    finding = merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {
                    "evidence": [
                        evidence_item(
                            "ev_rule",
                            "navigation",
                            "confirmed",
                            statement,
                            [SEG_COUPON_ENTRY],
                        )
                    ]
                }
            )
        ]
    )
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "F",
            "entry_screen_id": "login",
            "screens": [
                {
                    "screen_id": "login",
                    "name": "Login",
                    "source_refs": [ref(SEG_COUPON_ENTRY)],
                }
            ],
            "navigation": [],
            "rules": [
                {
                    "rule_id": "r1",
                    "description": statement,
                    "source_refs": [ref(SEG_COUPON_ENTRY)],
                }
            ],
            "source_refs": [ref(SEG_COUPON_ENTRY)],
        }
    )

    report = audit_coverage(flow, finding, total_segments=27)

    assert report.ok, "a rule honestly represents it"
    metrics = report.to_metrics()
    assert metrics[f"{DIAGNOSTIC}_count"] == 1
    assert "rule" in metrics[DIAGNOSTIC][0]["matched_kinds"]


def test_the_diagnostic_reads_no_statement_to_decide() -> None:
    """Requirement: structured fields only, never the prose.

    Two findings whose statements are quite different — one plainly a
    transition, one plainly a page size — produce identical verdicts, because
    the diagnostic reads `category`, `standing` and `matched_kinds` and nothing
    else.
    """
    flow = two_screen_flow([])
    page_size = merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {
                    "evidence": [
                        evidence_item(
                            "ev_nav",
                            "navigation",
                            "confirmed",
                            "Search results are paginated at twenty per page.",
                            [SEG_COUPON_ENTRY],
                        )
                    ]
                }
            )
        ]
    )

    first = audit_coverage(flow, navigation_finding(), total_segments=27).to_metrics()
    second = audit_coverage(flow, page_size, total_segments=27).to_metrics()

    assert first[f"{DIAGNOSTIC}_count"] == second[f"{DIAGNOSTIC}_count"] == 1
    assert first[DIAGNOSTIC][0]["matched_kinds"] == second[DIAGNOSTIC][0]["matched_kinds"]


def test_the_diagnostic_is_capped_like_every_other_metric_list() -> None:
    """Stored in `input_summary`, so it honours the same `limit`."""
    findings = merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {
                    "evidence": [
                        evidence_item(
                            f"ev_{index}",
                            "navigation",
                            "confirmed",
                            f"Transition number {index}.",
                            [SEG_COUPON_ENTRY],
                        )
                        for index in range(5)
                    ]
                }
            )
        ]
    )

    metrics = audit_coverage(two_screen_flow([]), findings, total_segments=27).to_metrics(limit=2)

    assert metrics[f"{DIAGNOSTIC}_count"] == 5
    assert len(metrics[DIAGNOSTIC]) == 2
