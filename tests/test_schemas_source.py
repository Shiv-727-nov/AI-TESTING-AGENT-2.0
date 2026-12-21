import json

import pytest
from pydantic import ValidationError

from app.schemas import SourceConfidence, SourceRef, SourceSegment, SourceType


def _error_types(exc: pytest.ExceptionInfo[ValidationError]) -> set[str]:
    return {e["type"] for e in exc.value.errors()}


# --- SourceRef ---------------------------------------------------------------


def test_explicit_ref_is_valid() -> None:
    ref = SourceRef.model_validate({"segment_id": "seg-001", "confidence": "explicit"})
    assert ref.confidence is SourceConfidence.EXPLICIT
    assert ref.inference_reason is None


def test_inferred_ref_with_reason_is_valid() -> None:
    ref = SourceRef.model_validate(
        {"segment_id": "seg-001", "confidence": "inferred", "inference_reason": "Implied by X"}
    )
    assert ref.confidence is SourceConfidence.INFERRED
    assert ref.inference_reason == "Implied by X"


def test_inferred_ref_reason_is_optional() -> None:
    ref = SourceRef.model_validate({"segment_id": "seg-001", "confidence": "inferred"})
    assert ref.inference_reason is None


def test_explicit_ref_rejects_inference_reason() -> None:
    with pytest.raises(ValidationError, match="only allowed when confidence is 'inferred'"):
        SourceRef.model_validate(
            {"segment_id": "seg-001", "confidence": "explicit", "inference_reason": "because"}
        )


def test_inference_reason_is_stripped() -> None:
    ref = SourceRef.model_validate(
        {"segment_id": "seg-001", "confidence": "inferred", "inference_reason": "  because  "}
    )
    assert ref.inference_reason == "because"


@pytest.mark.parametrize("reason", ["", "   "])
def test_blank_inference_reason_rejected(reason: str) -> None:
    with pytest.raises(ValidationError) as exc:
        SourceRef.model_validate(
            {"segment_id": "seg-001", "confidence": "inferred", "inference_reason": reason}
        )
    assert _error_types(exc) == {"string_too_short"}


@pytest.mark.parametrize("confidence", ["EXPLICIT", "certain", "", None, 1])
def test_invalid_confidence_rejected(confidence: object) -> None:
    with pytest.raises(ValidationError) as exc:
        SourceRef.model_validate({"segment_id": "seg-001", "confidence": confidence})
    assert [tuple(e["loc"]) for e in exc.value.errors()] == [("confidence",)]


@pytest.mark.parametrize("missing", ["segment_id", "confidence"])
def test_ref_required_fields(missing: str) -> None:
    data = {"segment_id": "seg-001", "confidence": "explicit"}
    del data[missing]
    with pytest.raises(ValidationError) as exc:
        SourceRef.model_validate(data)
    assert exc.value.errors()[0]["type"] == "missing"
    assert exc.value.errors()[0]["loc"] == (missing,)


@pytest.mark.parametrize("segment_id", ["", "   ", "seg 001", "-seg", "x" * 65, 42, None])
def test_malformed_segment_id_rejected(segment_id: object) -> None:
    with pytest.raises(ValidationError):
        SourceRef.model_validate({"segment_id": segment_id, "confidence": "explicit"})


def test_ref_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError) as exc:
        SourceRef.model_validate({"segment_id": "seg-001", "confidence": "explicit", "page": 3})
    assert _error_types(exc) == {"extra_forbidden"}


def test_ref_json_roundtrip() -> None:
    ref = SourceRef.model_validate(
        {"segment_id": "seg-001", "confidence": "inferred", "inference_reason": "Implied by X"}
    )
    payload = ref.model_dump_json()
    # The three server-derived fields round-trip as their defaults. They are
    # present in the serialised form — a stored artifact must be able to carry a
    # span and a stage history — and absent from the provider-facing schema,
    # which `test_the_provider_never_sees_the_server_derived_fields` pins.
    assert json.loads(payload) == {
        "segment_id": "seg-001",
        "confidence": "inferred",
        "inference_reason": "Implied by X",
        "supporting_quote": None,
        "start_char": None,
        "end_char": None,
        "asserted_by": [],
    }
    assert SourceRef.model_validate_json(payload) == ref


def test_a_ref_from_an_older_artifact_still_validates() -> None:
    """Backward compatibility: the new fields are optional, so old JSON loads.

    Every `FlowVersion` already stored was written before these fields existed.
    Reading one back must not require rewriting it.
    """
    old_shape = {"segment_id": "seg-001", "confidence": "explicit"}
    ref = SourceRef.model_validate(old_shape)
    assert ref.has_span is False
    assert ref.asserted_by == []
    assert ref.excerpt_from("anything") is None


def test_the_provider_never_sees_the_server_derived_fields() -> None:
    """A model cannot invent an offset it was never shown a field for."""
    from app.schemas.flow import Screen

    properties = Screen.model_json_schema()["$defs"]["SourceRef"]["properties"]
    assert sorted(properties) == ["confidence", "inference_reason", "segment_id"]
    # `supporting_quote` is hidden here too: it is re-declared visibly only on
    # the transcript extraction citation shapes, so the capture and flow
    # contracts are unchanged.
    assert "supporting_quote" not in properties


@pytest.mark.parametrize(
    "payload",
    [
        {"start_char": 5},
        {"end_char": 5},
        {"start_char": 5, "end_char": 5},
        {"start_char": 6, "end_char": 5},
        {"start_char": -1, "end_char": 5},
    ],
)
def test_a_malformed_span_is_refused(payload: dict[str, int]) -> None:
    """Half-specified, empty, reversed and negative spans are all rejected."""
    with pytest.raises(ValidationError):
        SourceRef.model_validate({"segment_id": "seg-001", "confidence": "explicit", **payload})


def test_a_valid_span_selects_the_excerpt() -> None:
    ref = SourceRef.model_validate(
        {
            "segment_id": "seg-001",
            "confidence": "explicit",
            "start_char": 4,
            "end_char": 9,
        }
    )
    assert ref.has_span is True
    assert ref.excerpt_from("the quick brown fox") == "quick"


# --- SourceSegment -----------------------------------------------------------

SEGMENT = {
    "segment_id": "seg-001",
    "text": "  The user enters an email address.",
    "source_type": "pdf",
    "ordinal": 0,
    "page": 1,
    "metadata": {"heading": "Login"},
}


def test_segment_is_valid_and_roundtrips() -> None:
    segment = SourceSegment.model_validate(SEGMENT)
    assert segment.source_type is SourceType.PDF
    assert segment.text == SEGMENT["text"], "source text must be kept verbatim"
    assert segment.model_dump(mode="json", exclude_unset=True) == SEGMENT
    assert SourceSegment.model_validate_json(segment.model_dump_json()) == segment


def test_media_segment_with_timing_is_valid() -> None:
    segment = SourceSegment.model_validate(
        {
            "segment_id": "seg-010",
            "text": "Then click continue.",
            "source_type": "transcript",
            "ordinal": 4,
            "start_time": 12.5,
            "end_time": 15.0,
        }
    )
    assert (segment.start_time, segment.end_time, segment.page) == (12.5, 15.0, None)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("page", 0),
        ("ordinal", -1),
        ("start_time", -0.1),
        ("text", "   "),
        ("text", ""),
        ("source_type", "word"),
        ("metadata", ["not", "a", "dict"]),
    ],
)
def test_segment_invalid_values_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError) as exc:
        SourceSegment.model_validate({**SEGMENT, field: value})
    assert exc.value.errors()[0]["loc"] == (field,)


def test_segment_end_before_start_rejected() -> None:
    with pytest.raises(ValidationError, match="end_time must be greater than or equal"):
        SourceSegment.model_validate({**SEGMENT, "start_time": 5.0, "end_time": 4.0})


@pytest.mark.parametrize("missing", ["segment_id", "text", "source_type", "ordinal"])
def test_segment_required_fields(missing: str) -> None:
    data = {k: v for k, v in SEGMENT.items() if k != missing}
    with pytest.raises(ValidationError) as exc:
        SourceSegment.model_validate(data)
    assert exc.value.errors()[0]["type"] == "missing"


def test_source_type_matches_orm_enum() -> None:
    from app.models.enums import SourceType as OrmSourceType

    assert [m.value for m in SourceType] == [m.value for m in OrmSourceType]
