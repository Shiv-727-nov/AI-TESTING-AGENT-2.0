"""A threshold stated as a field validation represents a `boundary` finding.

Pinned on a real failure whose requirement was sitting in the artifact the whole
time. A 27-segment English run was rejected with:

    completeness_error — the reconstructed flow leaves transcript requirements
    unrepresented
      ev_0024 (boundary, confirmed): seg_3baa5a_0022, seg_3baa5a_0023
      matched_kinds: []

The captured flow — preserved because the previous task made a completeness
failure write one — shows those segments cited by a claim that states the
requirement precisely:

    screen  checkout-review
    element coupon-code
    validation "A coupon with a minimum order requirement of 1,000 is rejected
                at 999.99 and accepted at exactly 1,000."
    refs    ['seg_3baa5a_0022', 'seg_3baa5a_0023']

And the segments are the coupon boundary, not the search discussion:

    seg_3baa5a_0022  "Minimum order is 1,000. Cart is 999.99. Arun - Backend
                      Developer Coupon rejected."
    seg_3baa5a_0023  "Neha - QA Tester Exactly 1,000? Arun - Backend Developer
                      Accepted, assuming all other conditions pass."

So the extractor was right, the synthesis was right — and more precise than a
flow-level rule would have been, because `Flow`'s own `Validation.kind` is
documented as "required, format, length, **range**". The audit was wrong:
`boundary` accepted `ClaimKind.RULE` only, so a `Validation` scored
`not_represented` and the run failed with the requirement in hand.

`Validation` is now accepted wherever `RULE` is: both state a constraint, and
differ only in whether it is pinned to the control it constrains. The guard is
untouched — a screen, element, action or navigation edge that merely cites the
same turn still cannot represent a behavioural finding.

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

SEG_MINIMUM = "seg_3baa5a_0022"
SEG_EXACTLY = "seg_3baa5a_0023"

#: What the segments actually say. Recorded because the investigation twice went
#: after the wrong text, and the premise belongs in the test.
SEGMENT_TEXT: dict[str, str] = {
    SEG_MINIMUM: (
        "Minimum order is 1,000. Cart is 999.99. Arun - Backend Developer Coupon rejected."
    ),
    SEG_EXACTLY: (
        "Neha - QA Tester Exactly 1,000? Arun - Backend Developer Accepted, assuming "
        "all other conditions pass. Ravi - QA Lead Floating-point issue?"
    ),
}

BOUNDARY_STATEMENT = (
    "A coupon minimum order of 1,000 rejects a 999.99 cart and accepts exactly 1,000."
)

VALIDATION_DESCRIPTION = (
    "A coupon with a minimum order requirement of 1,000 is rejected at 999.99 and "
    "accepted at exactly 1,000."
)


def boundary_finding(category: str = "boundary") -> dict[str, Any]:
    """`ev_0024`, as the run produced it."""
    return evidence_item(
        "ev_0024", category, "confirmed", BOUNDARY_STATEMENT, [SEG_MINIMUM, SEG_EXACTLY]
    )


def one_finding(category: str = "boundary") -> list[Any]:
    return merge_evidence(
        [TranscriptEvidenceBatch.model_validate({"evidence": [boundary_finding(category)]})]
    )


def flow_with_the_threshold_as_a_validation() -> Flow:
    """The captured flow's shape: the threshold on the coupon field."""
    refs = [ref(SEG_MINIMUM), ref(SEG_EXACTLY)]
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
                            "validations": [
                                {
                                    "description": VALIDATION_DESCRIPTION,
                                    "kind": "range",
                                    "source_refs": refs,
                                }
                            ],
                            "source_refs": [ref(SEG_MINIMUM)],
                        }
                    ],
                    "source_refs": [ref(SEG_MINIMUM)],
                }
            ],
            "navigation": [],
            "rules": [],
            "source_refs": [ref(SEG_MINIMUM)],
        }
    )


# --- 1. the premise -----------------------------------------------------------------


def test_the_segments_are_a_threshold_not_a_search_requirement() -> None:
    """Documented, because the diagnosis depended on reading them."""
    assert "999.99" in SEGMENT_TEXT[SEG_MINIMUM]
    assert "Exactly 1,000?" in SEGMENT_TEXT[SEG_EXACTLY]
    for text in SEGMENT_TEXT.values():
        assert "page" not in text.lower(), "no pagination here"
        assert "token matching" not in text.lower()


def test_boundary_is_the_correct_category_for_this_statement() -> None:
    """Behaviour at and either side of an edge: that is what `boundary` is for."""
    item = TranscriptEvidenceBatch.model_validate({"evidence": [boundary_finding()]}).evidence[0]

    assert item.category is EvidenceCategory.BOUNDARY
    assert item.standing.value == "confirmed"
    assert item.is_requirement_bearing


# --- 2. the regression --------------------------------------------------------------


def test_a_validation_represents_the_boundary_finding() -> None:
    """The exact failure: the threshold stated on the field now counts."""
    flow = flow_with_the_threshold_as_a_validation()

    report = audit_coverage(flow, one_finding(), total_segments=27)

    assert report.ok, [v.to_dict() for v in report.unrepresented]
    verdict = report.verdicts[0]
    assert verdict.state is CoverageState.REPRESENTED
    assert verdict.matched_kinds == (ClaimKind.VALIDATION,)


def test_the_citations_are_preserved_on_the_validation() -> None:
    """Traceability: both segments still cited by the claim that represents it."""
    flow = flow_with_the_threshold_as_a_validation()
    validation = flow.screens[0].elements[0].validations[0]

    assert [r.segment_id for r in validation.source_refs] == [SEG_MINIMUM, SEG_EXACTLY]
    assert all(r.confidence.value == "explicit" for r in validation.source_refs)
    assert all(r.inference_reason is None for r in validation.source_refs)


def test_a_flow_level_rule_still_represents_it_too() -> None:
    """The less precise representation keeps working."""
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "entry_screen_id": "s",
            "screens": [{"screen_id": "s", "name": "S", "source_refs": [ref(SEG_MINIMUM)]}],
            "rules": [
                {
                    "rule_id": "coupon-minimum",
                    "description": VALIDATION_DESCRIPTION,
                    "source_refs": [ref(SEG_MINIMUM), ref(SEG_EXACTLY)],
                }
            ],
            "source_refs": [ref(SEG_MINIMUM)],
        }
    )

    report = audit_coverage(flow, one_finding(), total_segments=27)

    assert report.ok
    assert report.verdicts[0].matched_kinds == (ClaimKind.RULE,)


@pytest.mark.parametrize(
    "category",
    [
        "boundary",
        "business_rule",
        "data_behavior",
        "error_behavior",
        "validation",
        "payment_behavior",
        "security",
        "api_contract",
        "authorization",
        "concurrency",
        "recovery_behavior",
        "accessibility",
        "browser_support",
        "state_transition",
    ],
)
def test_every_constraint_category_accepts_a_validation(category: str) -> None:
    """A validation is a rule in a more precise place, for all of them."""
    flow = flow_with_the_threshold_as_a_validation()

    report = audit_coverage(flow, one_finding(category), total_segments=27)

    assert report.ok, f"{category} must accept a validation stating the constraint"


# --- 3. the guard that must not move ------------------------------------------------


def flow_with_structural_claims_only() -> Flow:
    """Screens, elements and actions citing the segments — and no constraint."""
    refs = [ref(SEG_MINIMUM), ref(SEG_EXACTLY)]
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "f",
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
                    "actions": [
                        {
                            "action_id": "apply-coupon",
                            "description": "Apply the coupon.",
                            "source_refs": refs,
                        }
                    ],
                    "source_refs": refs,
                }
            ],
            "navigation": [],
            "rules": [],
            "source_refs": [ref(SEG_MINIMUM)],
        }
    )


@pytest.mark.parametrize(
    "category",
    [
        "boundary",
        "payment_behavior",
        "security",
        "api_contract",
        "authorization",
        "concurrency",
        "data_behavior",
        "business_rule",
        "recovery_behavior",
        "accessibility",
        "browser_support",
        "error_behavior",
    ],
)
def test_structural_claims_still_cannot_represent_a_behavioural_finding(
    category: str,
) -> None:
    """The false positive the mapping exists to prevent, still prevented.

    A screen, an element and an action all cite both segments, and none of them
    states the constraint. That must not count.
    """
    report = audit_coverage(
        flow_with_structural_claims_only(), one_finding(category), total_segments=27
    )

    assert not report.ok, f"{category} must not be covered by structural claims"
    assert report.verdicts[0].state is CoverageState.NOT_REPRESENTED
    assert report.verdicts[0].matched_kinds == ()


def test_the_constraint_set_is_exactly_rule_and_validation() -> None:
    """Pinned directly, so a future widening is a deliberate edit."""
    assert CATEGORY_CLAIMS[EvidenceCategory.BOUNDARY] == frozenset(
        {ClaimKind.RULE, ClaimKind.VALIDATION}
    )
    assert CATEGORY_CLAIMS[EvidenceCategory.PAYMENT_BEHAVIOR] == frozenset(
        {ClaimKind.RULE, ClaimKind.VALIDATION}
    )
    assert CATEGORY_CLAIMS[EvidenceCategory.STATE_TRANSITION] == frozenset(
        {ClaimKind.RULE, ClaimKind.VALIDATION, ClaimKind.NAVIGATION}
    )


def test_no_fake_representation_is_introduced() -> None:
    """A finding nothing cites is still unrepresented."""
    flow = flow_with_the_threshold_as_a_validation()
    elsewhere = merge_evidence(
        [
            TranscriptEvidenceBatch.model_validate(
                {
                    "evidence": [
                        evidence_item(
                            "ev_0099",
                            "boundary",
                            "confirmed",
                            "Inventory is reserved for exactly fifteen minutes.",
                            ["seg_3baa5a_0030"],
                        )
                    ]
                }
            )
        ]
    )

    report = audit_coverage(flow, elsewhere, total_segments=27)

    assert not report.ok
    assert report.verdicts[0].matched_kinds == ()


# --- 4. diagnosability --------------------------------------------------------------


def test_the_verdict_reports_what_the_requirement_was() -> None:
    """The statement is in the stored verdict, not only in the repair prompt.

    Without it a completeness failure reads as a category and two segment IDs,
    which twice sent an investigation after the wrong source text.
    """
    report = audit_coverage(flow_with_structural_claims_only(), one_finding(), total_segments=27)

    entry = report.unrepresented[0].to_dict()
    assert entry["statement"] == BOUNDARY_STATEMENT
    assert entry["segment_ids"] == [SEG_MINIMUM, SEG_EXACTLY]
    assert entry["matched_kinds"] == []
    assert report.to_metrics()["unrepresented_evidence"][0]["statement"] == (BOUNDARY_STATEMENT)


# --- 5. the prompt ------------------------------------------------------------------


def test_the_prompt_separates_a_threshold_from_a_plain_limit() -> None:
    """Question 7: `boundary` must not absorb every quoted number."""
    prompt = TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT

    assert TRANSCRIPT_EXTRACTION_PROMPT_VERSION >= 5
    assert "A 999.99 cart does not meet a 1,000 minimum" in prompt
    assert "Twenty products per page." in prompt
    assert "A page size is a business rule, not a boundary" in prompt


def test_the_prompt_forbids_bundling_several_requirements_into_one_finding() -> None:
    """The other half: one finding is one statement."""
    prompt = TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT

    assert "do not bundle several requirements into one finding" in prompt
    assert "carry **four** findings" in prompt


# --- 6. the whole path, offline -----------------------------------------------------


def test_the_full_path_completes_with_the_threshold_as_a_validation(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Extraction -> reconstruction -> navigation -> coverage, end to end."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    first_ids = [s.segment_id for s in chunks[0].segments]

    boundary = boundary_finding()
    boundary["source_refs"] = [ref(first_ids[0]), ref(first_ids[1])]
    first_batch = batch_for(first_ids, ENGLISH_FINDINGS[:3])
    first_batch["evidence"].append(boundary)
    batches = [first_batch if index == 0 else empty_batch() for index, _ in enumerate(chunks)]
    evidence = merged_evidence(batches)

    # The draft states the threshold as a validation on a declared element, which
    # is what the real synthesis did.
    draft = draft_for(evidence)
    draft["screens"][0]["elements"].append(
        {
            "element_id": "coupon-code",
            "label": "Coupon code",
            "element_type": "text_input",
            "validations": [
                {
                    "description": VALIDATION_DESCRIPTION,
                    "kind": "range",
                    "source_refs": [ref(first_ids[0]), ref(first_ids[1])],
                }
            ],
            "source_refs": [ref(first_ids[0])],
        }
    )
    service = transcript_service(*batches, draft, navigation_for(), attempts=0)

    result = service.reconstruct(db_session, project_id=project_id)

    assert result.traceability.ok is True
    flow = stored_flow(db_session, result)
    assert audit_coverage(flow, evidence, total_segments=len(segments)).ok
    stored = [v for s in flow.screens for el in s.elements for v in el.validations]
    assert any(v.description == VALIDATION_DESCRIPTION for v in stored)
    assert all(v.source_refs for v in stored), "citations survive the whole path"


def test_a_genuinely_missing_boundary_still_fails_the_run(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Completeness is not weakened: a dropped requirement still aborts."""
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

    assert exc.value.details["unresolved_evidence_unit_count"] >= 1
    # And the failure now says what was missing.
    assert all(e["statement"] for e in exc.value.details["unrepresented_evidence"])
