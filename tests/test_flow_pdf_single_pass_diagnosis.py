"""Why a PDF project's reconstruction returned 502, pinned deterministically.

A diagnostic module, not a fix. It reproduces the reported failure offline from
the run's own captured response and asserts, with evidence, three things a
future fix has to be aimed at:

1. **the PDF-specific path is not at fault.** The document ingested cleanly -
   32 ordered segments across 3 pages - and carries no observation metadata, so
   `SourceEvidence` finds no observed screens and the run routes to single-pass
   reconstruction. The walkthrough path was never involved;
2. **the rejection is the shared `Flow` contract doing its job.** The model
   returned three screens with no actions and three navigation edges naming
   three `action_id`s that do not exist, and `Flow._check_references` refused
   the dangling references;
3. **the walkthrough path is immune to exactly this**, because stage 2 picks
   `action_id` from an enumeration of what stage 1 declared, so an unknown one
   is not representable. That asymmetry is the finding: the protection exists
   and the document path does not have it.

Nothing here changes behaviour, and nothing here touches a protected module -
it imports them read-only. Offline throughout: no provider, no browser, no
database.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.flow.completeness import SourceEvidence
from app.flow.staged import FlowDraft, NavigationPlan, assemble_flow, build_scoped_navigation_model
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "pdf_single_pass_rejection"

#: The three edges the live run emitted, and the actions they named. None of
#: the three was declared on any screen.
DANGLING = {
    ("home-catalogue", "open-product-card"),
    ("home-catalogue", "navigate-to-cart"),
    ("product-details", "navigate-to-cart"),
}


def rejected_response() -> dict:
    """The model's answer, exactly as the run captured it."""
    return json.loads((FIXTURES / "rejected_flow_response.json").read_text(encoding="utf-8"))


def rejection() -> dict:
    """The validator's verdict, as the run stored it."""
    return json.loads((FIXTURES / "rejection.json").read_text(encoding="utf-8"))


def pdf_segments() -> list[SourceSegment]:
    """The project's persisted catalogue, exported read-only."""
    return [
        SourceSegment.model_validate(row)
        for row in json.loads((FIXTURES / "segments.json").read_text(encoding="utf-8"))
    ]


# --- 1. the document ingested correctly --------------------------------------


def test_the_pdf_ingested_cleanly_and_is_not_the_defect() -> None:
    """32 ordered segments over 3 pages, with the document's own structure.

    The PDF-specific path - extraction, normalisation, segmentation - produced
    a catalogue that names screens, controls and transitions. Whatever failed
    later, it was not this.
    """
    segments = pdf_segments()

    assert len(segments) == 32
    assert {segment.source_type.value for segment in segments} == {"pdf"}
    assert [segment.ordinal for segment in segments] == list(range(32))
    assert sorted({segment.page for segment in segments}) == [1, 2, 3]
    assert all(segment.text.strip() for segment in segments), "no empty segment"

    # The content the reconstruction had to work from is really there.
    corpus = " ".join(segment.text.lower() for segment in segments)
    for topic in ("screen", "cart", "add to cart", "navigation", "product details"):
        assert topic in corpus, topic


def test_the_document_routes_to_single_pass_not_the_walkthrough_path() -> None:
    """The routing fact, from the project's own segments.

    `_uses_staged_generation` turns on `SourceEvidence.screens`, which a PDF
    has none of - no recorded observation metadata. So this project took
    `_generate_valid_flow`, which the capture confirms: purpose
    `flow_reconstruction`, prompt version 6.
    """
    evidence = SourceEvidence.from_segments(pdf_segments())

    assert evidence.screens == {}, "a PDF records no observed screens"
    assert evidence.interactions == {}
    assert evidence.navigations == {}
    assert evidence.is_empty, "nothing here makes a completeness demand"

    stored = rejection()
    assert stored["purpose"] == "flow_reconstruction", "the single-pass purpose"
    assert stored["segment_count"] == 32


# --- 2. the rejection, reproduced from the captured answer -------------------


def test_the_captured_answer_declares_no_actions_at_all() -> None:
    """The first half of the failure: a skeleton."""
    response = rejected_response()

    assert [screen["screen_id"] for screen in response["screens"]] == [
        "home-catalogue",
        "product-details",
        "cart",
    ]
    assert all(not screen.get("actions") for screen in response["screens"])
    assert all(not screen.get("elements") for screen in response["screens"])
    assert len(response["navigation"]) == 3


def test_the_navigation_names_actions_that_were_never_declared() -> None:
    """The second half: three dangling references."""
    response = rejected_response()
    declared = {
        action["action_id"]
        for screen in response["screens"]
        for action in screen.get("actions", [])
    }

    named = {(edge["from_screen_id"], edge["action_id"]) for edge in response["navigation"]}

    assert declared == set(), "no action exists anywhere in the answer"
    assert named == DANGLING


def test_validating_the_captured_answer_reproduces_the_reported_502() -> None:
    """The exact failure, offline: `Flow` refuses the dangling references.

    This is what `GeminiProvider` turns into
    `LLMError("provider output did not match the requested schema")`, which
    `app.api.v1.flow` maps to HTTP 502.
    """
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(rejected_response())

    message = str(exc.value)
    for screen_id, action_id in DANGLING:
        assert f"{action_id!r} does not match any action on screen {screen_id!r}" in message


def test_the_stored_verdict_is_the_one_this_reproduces() -> None:
    """The fixture is the real run's, not a reconstruction of it."""
    stored = rejection()

    assert stored["error"]["message"] == "provider output did not match the requested schema"
    problem = stored["error"]["problems"][0]
    assert problem["type"] == "value_error"
    for _, action_id in DANGLING:
        assert action_id in problem["message"]

    # And the same sentence comes out of validating the captured answer here.
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(rejected_response())
    for _, action_id in DANGLING:
        assert action_id in str(exc.value)


def test_the_operator_is_told_which_references_dangle() -> None:
    """The 502 body is specific, not opaque.

    `output_problems` carries the validator's own sentence, so the diagnostic
    a reader receives already names the three actions and their screens. What
    is missing is a way for the run to survive, not a way to explain it.
    """
    problem = rejection()["error"]["problems"][0]

    assert "does not match any action on screen" in problem["message"]
    assert problem["message"].count("does not match any action") == 3


# --- 3. where the protection exists, and where it does not -------------------


def test_the_staged_path_cannot_express_this_answer_at_all() -> None:
    """The walkthrough path's immunity, demonstrated on the same bad edges.

    Stage 2 is asked against a schema built from the actions stage 1 actually
    declared, so `open-product-card` is not a value its `action_id` can take.
    The document path has no such narrowing, because there is no stage 1 to
    enumerate from - that is the asymmetry this failure sits in.
    """
    draft = FlowDraft.model_validate(
        {
            "schema_version": 1,
            "name": "Declared elsewhere",
            "source_refs": [{"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}],
            "screens": [
                {
                    "screen_id": "home-catalogue",
                    "name": "Home",
                    "source_refs": [{"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}],
                    "actions": [
                        {
                            "action_id": "a-real-action",
                            "description": "The user does something recorded",
                            "source_refs": [
                                {"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}
                            ],
                        }
                    ],
                },
                {
                    "screen_id": "product-details",
                    "name": "Product",
                    "source_refs": [{"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}],
                },
            ],
        }
    )
    scoped = build_scoped_navigation_model(draft.screens)

    with pytest.raises(ValidationError):
        scoped.model_validate(
            {
                "navigation": [
                    {
                        "from_screen_id": "home-catalogue",
                        "to_screen_id": "product-details",
                        "action_id": "open-product-card",
                        "source_refs": [
                            {"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}
                        ],
                    }
                ]
            }
        )


def test_the_single_pass_contract_accepts_the_same_edge_until_assembly() -> None:
    """And why the document path reaches the failure at all.

    `NavigationPlan` carries no validation of its own - `Flow` is the
    authority - so a dangling `action_id` is representable right up to the
    moment the flow is assembled, which is where the run died. Pinned so a
    future fix has somewhere to point: the gap is between "representable" and
    "valid", and only the document path has it.
    """
    plan = NavigationPlan.model_validate(
        {
            "navigation": [
                {
                    "from_screen_id": "home-catalogue",
                    "to_screen_id": "product-details",
                    "action_id": "open-product-card",
                    "source_refs": [{"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}],
                }
            ]
        }
    )
    assert plan.navigation[0].action_id == "open-product-card"

    draft = FlowDraft.model_validate(
        {
            "schema_version": 1,
            "name": "No such action",
            "source_refs": [{"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}],
            "screens": [
                {
                    "screen_id": name,
                    "name": name,
                    "source_refs": [{"segment_id": "seg_a1b2c3_0000", "confidence": "explicit"}],
                }
                for name in ("home-catalogue", "product-details")
            ],
        }
    )

    with pytest.raises(ValidationError, match="does not match any action"):
        assemble_flow(draft, plan)
