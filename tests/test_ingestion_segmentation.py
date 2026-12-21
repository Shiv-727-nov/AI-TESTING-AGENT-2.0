import pytest

from app.core.errors import SegmentationError
from app.ingestion.base import NormalizedDocument, TextBlock
from app.ingestion.segmentation import (
    MAX_SEGMENT_CHARS,
    MAX_SEGMENT_SENTENCES,
    MIN_SEGMENT_CHARS,
    segment_document,
    split_sentences,
)
from app.schemas.enums import SourceType


def doc(*blocks: TextBlock, source_type: SourceType = SourceType.TEXT) -> NormalizedDocument:
    return NormalizedDocument(
        source_type=source_type, filename="doc.txt", blocks=list(blocks), metadata={}
    )


# --- sentence splitting ------------------------------------------------------


def test_sentences_split_on_terminators() -> None:
    assert split_sentences("One. Two! Three? Four.") == ["One.", "Two!", "Three?", "Four."]


@pytest.mark.parametrize(
    "text",
    [
        "Contact Dr. Smith before sign in.",
        "Use a valid address, e.g. user@example.com for testing.",
        "The report by J. R. Adams is attached.",
        "Approx. 20 users are affected by this.",
    ],
)
def test_abbreviations_do_not_end_a_sentence(text: str) -> None:
    assert split_sentences(text) == [text]


def test_empty_text_has_no_sentences() -> None:
    assert split_sentences("   ") == []


# --- segment sizing ----------------------------------------------------------


def test_short_paragraph_becomes_one_segment() -> None:
    text = "The login screen collects an email address and a password from the user."
    segments = segment_document(doc(TextBlock(text=text)))
    assert [s.text for s in segments] == [text]


def test_segments_respect_size_and_sentence_limits() -> None:
    sentence = "The user enters a valid email address and a password on the login screen. "
    segments = segment_document(doc(TextBlock(text=sentence * 12)))

    assert len(segments) > 1
    for segment in segments:
        assert len(segment.text) <= MAX_SEGMENT_CHARS
        assert len(split_sentences(segment.text)) <= MAX_SEGMENT_SENTENCES
    # Only the last segment may fall below the minimum.
    assert all(len(s.text) >= MIN_SEGMENT_CHARS for s in segments[:-1])


def test_sentences_are_not_split_when_they_fit() -> None:
    a = "The user opens the login page and enters an email address into the email field."
    b = "The password field masks input."
    segments = segment_document(doc(TextBlock(text=f"{a} {b}")))
    assert segments[0].text == f"{a} {b}"


def test_over_long_sentence_splits_on_word_boundaries() -> None:
    words = ["requirement"] * 80
    segments = segment_document(doc(TextBlock(text=" ".join(words) + ".")))

    assert len(segments) > 1
    for segment in segments:
        assert len(segment.text) <= MAX_SEGMENT_CHARS
        assert "requiremen " not in segment.text, "words must not be cut in half"
    assert " ".join(s.text for s in segments).count("requirement") == 80


def test_single_word_longer_than_the_limit_is_cut() -> None:
    segments = segment_document(doc(TextBlock(text="x" * 700)))
    assert all(len(s.text) <= MAX_SEGMENT_CHARS for s in segments)
    assert "".join(s.text for s in segments) == "x" * 700


# --- ordering and metadata ---------------------------------------------------


def test_ordinals_are_contiguous_and_ordered() -> None:
    segments = segment_document(
        doc(
            TextBlock(text="First paragraph about the login screen and its fields."),
            TextBlock(text="Second paragraph about the dashboard and its widgets."),
            TextBlock(text="Third paragraph about the export button on the toolbar."),
        )
    )
    assert [s.ordinal for s in segments] == list(range(len(segments)))
    assert segments[0].text.startswith("First")
    assert segments[-1].text.startswith("Third")


def test_page_and_timing_metadata_survive_segmentation() -> None:
    segments = segment_document(
        doc(
            TextBlock(text="Page one content about sign in.", page=1, metadata={"page": 1}),
            TextBlock(
                text="An utterance from the recording.",
                start_time=12.5,
                end_time=15.0,
                metadata={"speaker": "Alice"},
            ),
        )
    )
    assert segments[0].page == 1 and segments[0].metadata["page"] == 1
    assert (segments[1].start_time, segments[1].end_time) == (12.5, 15.0)
    assert segments[1].metadata["speaker"] == "Alice"
    assert segments[1].metadata["block_index"] == 1
    assert segments[0].metadata["char_count"] == len(segments[0].text)


def test_blocks_never_merge_with_each_other() -> None:
    segments = segment_document(
        doc(TextBlock(text="Short one.", page=1), TextBlock(text="Short two.", page=2))
    )
    assert [(s.text, s.page) for s in segments] == [("Short one.", 1), ("Short two.", 2)]


def test_block_source_type_overrides_the_document_type() -> None:
    segments = segment_document(
        doc(
            TextBlock(text="From the PDF specification document.", source_type=SourceType.PDF),
            TextBlock(text="From the pasted notes instead."),
            source_type=SourceType.TEXT,
        )
    )
    assert segments[0].source_type is SourceType.PDF
    assert segments[1].source_type is SourceType.TEXT


def test_atomic_blocks_are_kept_whole() -> None:
    code = 'def handler():\n    return {"status": "ok"}  # short but multi-line'
    segments = segment_document(doc(TextBlock(text=code, atomic=True)))
    assert [s.text for s in segments] == [code]


# --- volume, unicode, failure modes ------------------------------------------


def test_very_long_document_segments_within_bounds() -> None:
    paragraphs = [
        TextBlock(
            text=(
                f"Requirement {i} states that the system must validate the input "
                f"before saving it. The user sees an error when validation fails."
            ),
            page=1 + i // 10,
        )
        for i in range(200)
    ]
    segments = segment_document(doc(*paragraphs))

    assert len(segments) >= 200
    assert [s.ordinal for s in segments] == list(range(len(segments)))
    assert all(len(s.text) <= MAX_SEGMENT_CHARS for s in segments)
    assert segments[0].page == 1 and segments[-1].page == 20


def test_unicode_text_is_segmented_without_loss() -> None:
    text = "ユーザーはログインします。" * 40
    segments = segment_document(doc(TextBlock(text=text)))

    assert all(len(s.text) <= MAX_SEGMENT_CHARS for s in segments)
    assert "".join(s.text for s in segments) == text


def test_emoji_and_mixed_scripts_survive() -> None:
    text = "Señor García clicks ✅ then sees مرحبا on screen."
    segments = segment_document(doc(TextBlock(text=text)))
    assert segments[0].text == text


def test_document_with_no_text_raises_segmentation_error() -> None:
    with pytest.raises(SegmentationError, match="no usable text"):
        segment_document(doc())


def test_whitespace_only_blocks_raise_segmentation_error() -> None:
    with pytest.raises(SegmentationError) as exc:
        segment_document(doc(TextBlock(text="   "), TextBlock(text="\n\n")))
    assert exc.value.details["block_count"] == 2
    assert exc.value.code == "segmentation_error"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"min_chars": 300, "max_chars": 50}, "invalid segment bounds"),
        ({"max_chars": 0}, "invalid segment bounds"),
        ({"max_sentences": 0}, "max_sentences"),
    ],
)
def test_invalid_bounds_rejected(kwargs: dict[str, int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        segment_document(doc(TextBlock(text="Some text here.")), **kwargs)
