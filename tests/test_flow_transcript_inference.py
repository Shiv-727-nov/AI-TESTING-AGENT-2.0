"""An inferred citation must be justified — at the schema, not after the call.

Pinned on a real failure, and the diagnosis is not the obvious one. A 27-segment
English transcript run was rejected with:

    transcript evidence did not cite its own segments
      12: cites a segment as inferred without an `inference_reason`
      19: cites a segment as inferred without an `inference_reason`

The captured batch shows the model had done nothing wrong. Finding 12:

    {"segment_id": "seg_3baa5a_0009", "confidence": "inferred",
     "inference_reason": "Response to the question in 0009 is provided in 0010."}
    {"segment_id": "seg_3baa5a_0010", "confidence": "explicit",
     "inference_reason": null}

A question in one segment cited as inferred support for the answer in the next,
with the reason stated — which is exactly what `TRACEABILITY_RULES` asks for and
exactly what `app.artifacts.traceability` checks. What rejected it was
`_check_evidence_citations`, which read the *finding-level*
`TranscriptEvidence.inference_reason` and only that. Two fields of the same name
exist, the prompt pointed at one, and the check read the other.

Two things follow, and both are tested here:

* the check now looks where the contract puts the reason — on the citation —
  and is per-citation rather than per-finding, which is stricter;
* and the shape the error message *described* is now unrepresentable.
  `SourceRef` enforces only the converse ("a reason is not allowed unless
  inferred"), so `{"confidence": "inferred", "inference_reason": null}`
  validates against it perfectly well, and the schema Gemini received said
  `inference_reason: string | null`. `build_evidence_model` closes that with a
  discriminated union whose inferred branch requires the field.

No provider is called and no key is read.
"""

import uuid
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.errors import LLMError
from app.flow.prompt import (
    TRANSCRIPT_EXTRACTION_PROMPT_VERSION,
    TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT,
)
from app.flow.service import TRANSCRIPT_EXTRACT_PURPOSE
from app.flow.transcript import (
    TranscriptEvidenceBatch,
    build_evidence_model,
    merge_evidence,
)
from app.llm.gemini import gemini_response_schema
from app.schemas.source import SourceRef
from tests.test_flow_transcript import (
    calls_of,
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
    inference_reason_defect,
    merged_evidence,
    navigation_for,
    ref,
)

# --- the exact findings from the run ------------------------------------------------

#: `evidence_id` 12, verbatim: a question cited as inferred support for the
#: answer that follows it, with the reason on the citation.
REAL_FINDING_12: dict[str, Any] = {
    "evidence_id": "12",
    "category": "authorization",
    "standing": "confirmed",
    "normalized_statement": (
        "Users with unverified emails are redirected to email verification and "
        "cannot proceed to the payment step."
    ),
    "source_refs": [
        {
            "segment_id": "seg_3baa5a_0009",
            "confidence": "inferred",
            "inference_reason": "Response to the question in 0009 is provided in 0010.",
        },
        {
            "segment_id": "seg_3baa5a_0010",
            "confidence": "explicit",
            "inference_reason": None,
        },
    ],
    "inference_reason": None,
    "open_question": None,
}

#: `evidence_id` 19, verbatim, the same shape.
REAL_FINDING_19: dict[str, Any] = {
    "evidence_id": "19",
    "category": "element",
    "standing": "confirmed",
    "normalized_statement": "Coupon codes are entered on the order review page.",
    "source_refs": [
        {
            "segment_id": "seg_3baa5a_0017",
            "confidence": "inferred",
            "inference_reason": "Response to the prompt in 0017 is provided in 0018.",
        },
        {
            "segment_id": "seg_3baa5a_0018",
            "confidence": "explicit",
            "inference_reason": None,
        },
    ],
    "inference_reason": None,
    "open_question": None,
}


# --- 1. why the old shape was legal ------------------------------------------------


def test_the_base_contract_allows_an_unjustified_inference() -> None:
    """The asymmetry at the root of it: only the converse is enforced."""
    allowed = SourceRef.model_validate(
        {"segment_id": "seg_x_0001", "confidence": "inferred", "inference_reason": None}
    )
    assert allowed.inference_reason is None, "valid against SourceRef, which is the problem"

    with pytest.raises(ValidationError, match="only allowed when confidence is 'inferred'"):
        SourceRef.model_validate(
            {
                "segment_id": "seg_x_0001",
                "confidence": "explicit",
                "inference_reason": "why",
            }
        )


def test_the_extraction_schema_now_requires_the_reason_when_inferred() -> None:
    """What Gemini is told, as a `oneOf` of the two legal shapes."""
    schema = gemini_response_schema(build_evidence_model())

    inferred = schema["$defs"]["InferredRef"]
    explicit = schema["$defs"]["ExplicitRef"]
    assert "inference_reason" in inferred["required"], "mandatory on an inferred citation"
    assert inferred["properties"]["inference_reason"] == {
        "title": "Inference Reason",
        "type": "string",
    }, "a string, never null"
    assert inferred["properties"]["confidence"]["enum"] == ["inferred"]
    assert explicit["properties"]["inference_reason"] == {
        "title": "Inference Reason",
        "type": "null",
    }, "and forbidden on an explicit one"
    assert explicit["properties"]["confidence"]["enum"] == ["explicit"]


def test_the_two_shapes_are_a_closed_choice() -> None:
    """`oneOf`, which is in the subset the provider accepts."""
    schema = gemini_response_schema(build_evidence_model())
    refs = schema["$defs"]["DeclaredTranscriptEvidence"]["properties"]["source_refs"]

    # `anyOf` on the wire: see `app.llm.gemini._reduce`, which rewrites the
    # `oneOf` of a discriminated union to the keyword the SDK accepts.
    assert [branch["$ref"] for branch in refs["items"]["anyOf"]] == [
        "#/$defs/ExplicitRef",
        "#/$defs/InferredRef",
    ]


# --- 2. the exact failure, now unrepresentable --------------------------------------


def unjustified(evidence_id: str) -> dict[str, Any]:
    """The shape the error message described: inferred, no reason."""
    item = evidence_item(evidence_id, "business_rule", "confirmed", "Something derived.", [])
    item["source_refs"] = [
        {"segment_id": "seg_x_0001", "confidence": "inferred", "inference_reason": None}
    ]
    return item


def test_two_unjustified_inferences_are_rejected_by_the_schema() -> None:
    """The regression: the batch cannot even be built, let alone sent.

    Two findings, matching the two the real run was rejected for, in the shape
    the error message described rather than the shape the model actually sent.
    """
    model = build_evidence_model()

    with pytest.raises(ValidationError) as exc:
        model.model_validate({"evidence": [unjustified("12"), unjustified("19")]})

    assert "inference_reason" in str(exc.value)
    # Still accepted by the base contract, which is why the schema had to change.
    assert TranscriptEvidenceBatch.model_validate(
        {"evidence": [unjustified("12"), unjustified("19")]}
    )


def test_a_missing_reason_key_is_rejected_too() -> None:
    """Absent is not a loophole around null: the field is in `required`."""
    model = build_evidence_model()
    item = evidence_item("12", "business_rule", "confirmed", "Derived.", [])
    item["source_refs"] = [{"segment_id": "seg_x_0001", "confidence": "inferred"}]

    with pytest.raises(ValidationError):
        model.model_validate({"evidence": [item]})


@pytest.mark.parametrize("blank", ["", "   ", "\t", "\n  "])
def test_a_blank_reason_is_rejected(blank: str) -> None:
    """`NonEmptyStr`, so whitespace is not a justification."""
    model = build_evidence_model()
    item = evidence_item("12", "business_rule", "confirmed", "Derived.", [])
    item["source_refs"] = [
        {"segment_id": "seg_x_0001", "confidence": "inferred", "inference_reason": blank}
    ]

    with pytest.raises(ValidationError):
        model.model_validate({"evidence": [item]})


def test_a_reason_on_an_explicit_citation_is_rejected() -> None:
    """The converse, now enforced at the schema rather than only after."""
    model = build_evidence_model()
    item = evidence_item("12", "business_rule", "confirmed", "Stated.", [])
    item["source_refs"] = [
        {
            "segment_id": "seg_x_0001",
            "confidence": "explicit",
            "inference_reason": "not allowed here",
        }
    ]

    with pytest.raises(ValidationError):
        model.model_validate({"evidence": [item]})


# --- 3. the shapes that must keep working -------------------------------------------


def test_a_valid_confirmed_finding_is_accepted() -> None:
    model = build_evidence_model()

    batch = model.model_validate(
        {
            "evidence": [
                evidence_item("1", "validation", "confirmed", "Phone is mandatory.", ["seg_x_0004"])
            ]
        }
    )

    item = batch.evidence[0]
    assert item.source_refs[0].confidence.value == "explicit"
    assert item.source_refs[0].inference_reason is None


def test_a_valid_inferred_finding_with_a_reason_is_accepted() -> None:
    """The real findings 12 and 19, which should never have been rejected."""
    model = build_evidence_model()

    batch = model.model_validate({"evidence": [REAL_FINDING_12, REAL_FINDING_19]})

    assert len(batch.evidence) == 2
    for item in batch.evidence:
        inferred = [r for r in item.source_refs if r.confidence.value == "inferred"]
        assert inferred, "each finding mixes an inferred and an explicit citation"
        assert all(r.inference_reason for r in inferred)
        explicit = [r for r in item.source_refs if r.confidence.value == "explicit"]
        assert all(r.inference_reason is None for r in explicit)


def test_an_unresolved_finding_with_an_open_question_is_accepted() -> None:
    """The third shape the prompt's example shows."""
    model = build_evidence_model()

    batch = model.model_validate(
        {
            "evidence": [
                evidence_item(
                    "3",
                    "ambiguity",
                    "unresolved",
                    "The return-window cut-off is not settled.",
                    ["seg_x_0021"],
                    open_question="Delivery timestamp or end of that day.",
                )
            ]
        }
    )

    assert batch.evidence[0].standing.value == "unresolved"
    assert batch.evidence[0].open_question


def test_the_narrowed_model_round_trips_into_the_plain_contract() -> None:
    """The narrowing never reaches storage, as with the navigation stage."""
    model = build_evidence_model()
    narrowed = model.model_validate({"evidence": [REAL_FINDING_12]})

    plain = TranscriptEvidenceBatch.model_validate(narrowed.model_dump())

    assert type(plain) is TranscriptEvidenceBatch
    assert plain.evidence[0].source_refs[0].inference_reason == (
        "Response to the question in 0009 is provided in 0010."
    )
    merged = merge_evidence([plain])
    assert [r.segment_id for r in merged[0].source_refs] == [
        "seg_3baa5a_0009",
        "seg_3baa5a_0010",
    ], "citations and their order survive the merge"


# --- 4. the check reads the citation, not only the finding --------------------------


def test_the_real_batch_is_no_longer_rejected(db_session: Session, project_id: uuid.UUID) -> None:
    """The run that failed, replayed: a reason on the citation now satisfies it.

    This is the regression proper. The findings are the real ones, rewritten
    onto this chunk's segment IDs, with the reason where the model put it and
    the finding-level field left null — exactly the shape that was rejected.
    """
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    first, second = segments[0].segment_id, segments[1].segment_id

    mixed = evidence_item("12", "authorization", "confirmed", "Unverified users cannot pay.", [])
    mixed["source_refs"] = [
        {
            "segment_id": first,
            "confidence": "inferred",
            "inference_reason": f"The question in {first} is answered in {second}.",
        },
        {"segment_id": second, "confidence": "explicit", "inference_reason": None},
    ]
    assert mixed.get("inference_reason") is None, "the finding-level field stays empty"

    # Appended to a batch that already cites every segment of its chunk, so no
    # second look fires and the script stays aligned with the calls made.
    first_batch = batch_for([s.segment_id for s in chunks[0].segments], ENGLISH_FINDINGS[:3])
    first_batch["evidence"].append(mixed)
    batches = [first_batch if index == 0 else empty_batch() for index, _ in enumerate(chunks)]
    evidence = merged_evidence(batches)
    service = transcript_service(*batches, draft_for(evidence), navigation_for(), attempts=0)

    result = service.reconstruct(db_session, project_id=project_id)

    assert result.traceability.ok is True
    assert stored_flow(db_session, result).screens, "the run completed and persisted"

    # The inferred citation and its reason survive extraction and the merge.
    # (The synthesis *fixture* rebuilds citations as explicit, so the artifact is
    # not where this is observable — the evidence is.)
    carried = [r for item in evidence for r in item.source_refs if r.confidence.value == "inferred"]
    assert carried, "the inferred citation reached the merged evidence"
    assert all(r.inference_reason for r in carried), "with its reason intact"


def test_a_finding_level_reason_still_satisfies_the_check(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Nothing that passed before fails now: the old location still counts."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)

    item = evidence_item("1", "business_rule", "confirmed", "Derived as a whole.", [])
    item["source_refs"] = [
        {
            "segment_id": segments[0].segment_id,
            "confidence": "inferred",
            "inference_reason": "stated on the citation",
        }
    ]
    item["inference_reason"] = "and also on the finding"

    first_batch = batch_for([s.segment_id for s in chunks[0].segments], ENGLISH_FINDINGS[:3])
    first_batch["evidence"].append(item)
    batches = [first_batch if index == 0 else empty_batch() for index, _ in enumerate(chunks)]
    evidence = merged_evidence(batches)
    service = transcript_service(*batches, draft_for(evidence), navigation_for(), attempts=0)

    assert service.reconstruct(db_session, project_id=project_id).traceability.ok is True


def test_the_check_is_per_citation_and_names_the_segment(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Stricter than before, and the message says which citation is at fault.

    The plain contract still admits an unjustified inference, so the check is
    the layer that catches one arriving by any route other than the narrowed
    schema — a hand-built batch, a provider that ignored the narrowing.
    """
    from app.flow.service import FlowReconstructionService

    batch = TranscriptEvidenceBatch.model_validate({"evidence": [unjustified("12")]})

    with pytest.raises(LLMError, match="did not cite its own segments") as exc:
        FlowReconstructionService._check_evidence_citations(
            batch, allowed=frozenset({"seg_x_0001"})
        )

    problems = [p["detail"] for p in exc.value.details["problems"]]
    assert any("seg_x_0001" in p and "inferred" in p for p in problems), problems
    assert exc.value.details["defective_evidence_ids"] == ["12"]


# --- 5. the prompt ------------------------------------------------------------------


def test_the_prompt_shows_all_three_shapes_and_names_the_field() -> None:
    """A concrete example, in the repository's own vocabulary."""
    prompt = TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT

    assert TRANSCRIPT_EXTRACTION_PROMPT_VERSION >= 3, "bumped with the new text"
    assert "WHAT A FINDING LOOKS LIKE" in prompt
    for term in (
        '"confidence": "explicit"',
        '"confidence": "inferred"',
        '"standing": "confirmed"',
        '"standing": "unresolved"',
        "open_question",
        "inference_reason",
    ):
        assert term in prompt, term
    # The disambiguation this failure turned on.
    assert "belongs on the" in prompt
    assert "leave it null when each citation already explains itself" in prompt
    # And the instruction not to invent a justification.
    assert "do not mark it inferred" in prompt


def test_the_prompt_says_what_to_do_instead_of_guessing() -> None:
    """An unsupportable inference becomes an explicit or unresolved finding."""
    prompt = TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT

    assert 'standing "unresolved"' in prompt
    assert "Guessing a reason is worse" in prompt


# --- 6. the old fixture, kept as proof ----------------------------------------------


def test_the_old_failing_fixture_is_now_caught_a_layer_earlier() -> None:
    """`inference_reason_defect` is unrepresentable, which is why it moved.

    The targeted-repair tests use `foreign_citation_defect` now: a citation
    naming a segment outside the chunk, which the schema genuinely cannot
    prevent because segment IDs are not enumerated.
    """
    rejected, _, defective_ids, _ = inference_reason_defect(["seg_x_0001", "seg_x_0002"])

    with pytest.raises(ValidationError):
        build_evidence_model().model_validate(rejected)

    assert defective_ids == ("EV-054", "EV-062", "EV-064-1")
    assert TranscriptEvidenceBatch.model_validate(rejected), "the plain contract allows it"


def test_the_extraction_stage_asks_for_the_narrowed_schema(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Wired: the schema the service requests is the one that constrains."""
    segments = english_segments()
    seed_transcript(db_session, project_id, segments)
    chunks = chunk_segments(segments)
    batches = [
        batch_for([s.segment_id for s in chunk.segments], ENGLISH_FINDINGS[:3]) for chunk in chunks
    ]
    evidence = merged_evidence(batches)
    service = transcript_service(*batches, draft_for(evidence), navigation_for(), attempts=0)

    service.reconstruct(db_session, project_id=project_id)

    extraction = [c for c in calls_of(service) if c.purpose == TRANSCRIPT_EXTRACT_PURPOSE]
    assert extraction
    for call in extraction:
        assert call.schema is build_evidence_model()
        assert issubclass(call.schema, TranscriptEvidenceBatch), "still the base contract"
        assert "InferredRef" in gemini_response_schema(call.schema)["$defs"]


def test_traceability_still_rejects_an_unjustified_inference_in_a_flow() -> None:
    """The shared rule is untouched: `app.artifacts.traceability` still checks it."""
    from app.flow.traceability import Origin, check_traceability
    from app.schemas.flow import Flow

    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "f",
            "entry_screen_id": "s",
            "screens": [
                {
                    "screen_id": "s",
                    "name": "S",
                    "source_refs": [{"segment_id": "seg_x_0001", "confidence": "inferred"}],
                }
            ],
            "rules": [],
            "source_refs": [ref("seg_x_0001")],
        }
    )

    report = check_traceability(flow, {"seg_x_0001"}, origin=Origin.AI_GENERATED)

    assert not report.ok
    assert any("inference_reason" in str(p) for p in report.problems)
