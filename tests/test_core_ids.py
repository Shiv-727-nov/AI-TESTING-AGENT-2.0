import uuid

import pytest

from app.core.ids import (
    DOC_SHORT_ID_LENGTH,
    MAX_SEGMENT_ID_LENGTH,
    ParsedSegmentId,
    doc_short_id,
    is_valid_segment_id,
    make_segment_id,
    parse_segment_id,
)
from app.schemas import SourceRef, SourceSegment

DOC = uuid.UUID("7f3a9165-0000-4000-8000-000000000001")


# --- generation --------------------------------------------------------------


def test_canonical_format() -> None:
    assert make_segment_id(DOC, 4) == "seg_7f3a91_0004"


def test_generation_is_deterministic() -> None:
    assert make_segment_id(DOC, 4) == make_segment_id(DOC, 4)
    assert make_segment_id(str(DOC), 4) == make_segment_id(DOC, 4)


@pytest.mark.parametrize(
    ("ordinal", "expected"),
    [
        (0, "seg_7f3a91_0000"),
        (4, "seg_7f3a91_0004"),
        (9999, "seg_7f3a91_9999"),
        (10000, "seg_7f3a91_10000"),
        (123456, "seg_7f3a91_123456"),
    ],
)
def test_ordinal_padding_is_consistent(ordinal: int, expected: str) -> None:
    assert make_segment_id(DOC, ordinal) == expected


def test_longer_doc_short_id_for_collision_recovery() -> None:
    assert make_segment_id(DOC, 4, length=12) == "seg_7f3a91650000_0004"


def test_negative_ordinal_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        make_segment_id(DOC, -1)


@pytest.mark.parametrize("ordinal", ["4", 4.0, True, None])
def test_non_integer_ordinal_rejected(ordinal: object) -> None:
    with pytest.raises(TypeError):
        make_segment_id(DOC, ordinal)  # type: ignore[arg-type]


@pytest.mark.parametrize("document_id", ["not-a-uuid", ""])
def test_malformed_document_id_rejected(document_id: str) -> None:
    with pytest.raises(ValueError, match="not a valid UUID"):
        make_segment_id(document_id, 1)


@pytest.mark.parametrize("document_id", [42, None, b"7f3a9165", uuid.UUID])
def test_non_uuid_document_id_rejected(document_id: object) -> None:
    with pytest.raises(TypeError):
        make_segment_id(document_id, 1)  # type: ignore[arg-type]


@pytest.mark.parametrize("length", [0, 5, 33, 64])
def test_invalid_short_id_length_rejected(length: int) -> None:
    with pytest.raises(ValueError):
        doc_short_id(DOC, length=length)


def test_oversized_segment_id_rejected() -> None:
    with pytest.raises(ValueError, match="exceeds 64 characters"):
        make_segment_id(DOC, 10**60)


# --- uniqueness & length -----------------------------------------------------


def test_ids_are_unique_and_within_column_limit() -> None:
    documents = [uuid.uuid5(uuid.NAMESPACE_URL, f"https://example.test/doc/{i}") for i in range(64)]
    short_ids = {doc_short_id(d) for d in documents}
    assert len(short_ids) == len(documents), "sample documents must have distinct short ids"

    ids = [make_segment_id(d, ordinal) for d in documents for ordinal in range(16)]
    assert len(set(ids)) == len(ids) == 1024
    assert all(len(i) <= MAX_SEGMENT_ID_LENGTH for i in ids)
    assert all(is_valid_segment_id(i) for i in ids)


def test_same_ordinal_in_different_documents_differs() -> None:
    other = uuid.UUID("00112233-0000-4000-8000-000000000002")
    assert make_segment_id(DOC, 7) != make_segment_id(other, 7)


# --- parsing -----------------------------------------------------------------


def test_parse_round_trip() -> None:
    parsed = parse_segment_id(make_segment_id(DOC, 4))
    assert parsed == ParsedSegmentId(doc_short_id="7f3a91", ordinal=4)
    assert make_segment_id(DOC, parsed.ordinal) == "seg_7f3a91_0004"


def test_parse_wide_ordinal() -> None:
    assert parse_segment_id("seg_7f3a91_123456").ordinal == 123456


@pytest.mark.parametrize(
    "segment_id",
    [
        "seg_7f3a91_4",  # not padded
        "seg_7f3a91_004",  # under-padded
        "SEG_7f3a91_0004",  # wrong prefix case
        "seg_7F3A91_0004",  # uppercase hex
        "seg_7f3a9_0004",  # short id too short
        "seg_zzzzzz_0004",  # non-hex short id
        "segment_7f3a91_0004",  # wrong prefix
        "seg__0004",  # missing short id
        "seg_7f3a91_",  # missing ordinal
        "seg_7f3a91_0004_extra",  # trailing junk
        "seg_7f3a91_-0004",  # signed ordinal
        " seg_7f3a91_0004",  # leading space
        "seg_7f3a91_0004 ",  # trailing space
        "",
        "seg_" + "a" * 32 + "_" + "9" * 40,  # too long
    ],
)
def test_invalid_ids_rejected(segment_id: str) -> None:
    assert is_valid_segment_id(segment_id) is False
    with pytest.raises(ValueError):
        parse_segment_id(segment_id)


@pytest.mark.parametrize("segment_id", [None, 42, b"seg_7f3a91_0004", ["seg_7f3a91_0004"]])
def test_non_string_ids_rejected(segment_id: object) -> None:
    assert is_valid_segment_id(segment_id) is False
    with pytest.raises(TypeError):
        parse_segment_id(segment_id)  # type: ignore[arg-type]


# --- compatibility with the Pydantic contracts --------------------------------


def test_generated_ids_are_accepted_by_source_schemas() -> None:
    segment_id = make_segment_id(DOC, 4)

    ref = SourceRef.model_validate({"segment_id": segment_id, "confidence": "explicit"})
    assert ref.segment_id == segment_id

    segment = SourceSegment.model_validate(
        {
            "segment_id": segment_id,
            "text": "The user enters an email address.",
            "source_type": "pdf",
            "ordinal": 4,
        }
    )
    assert parse_segment_id(segment.segment_id).ordinal == segment.ordinal


def test_longest_possible_id_still_fits_the_contracts() -> None:
    segment_id = make_segment_id(DOC, 9999, length=32)
    assert len(segment_id) <= MAX_SEGMENT_ID_LENGTH
    assert (
        SourceRef.model_validate({"segment_id": segment_id, "confidence": "explicit"}).segment_id
        == segment_id
    )


def test_default_short_id_length_is_six() -> None:
    assert DOC_SHORT_ID_LENGTH == 6
    assert len(doc_short_id(DOC)) == 6
