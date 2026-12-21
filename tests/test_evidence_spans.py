"""Turning a candidate quotation into a verified span, or refusing to.

The contract: `(start_char, end_char)` is zero-based and half-open, measured in
Python characters of the segment's **stored text** — the same string the
resolver returns. One string, named once, so an offset means the same thing to
everyone who reads it.

The refusals matter as much as the successes, which is why most of this file is
about them. A quotation that is not in the source, or that appears twice, earns
no span: the reference stays segment-level, which is a weaker claim but a true
one. Manufacturing an offset, or silently taking the first of several matches,
would turn a guess into a coordinate — and a coordinate is exactly what a
reviewer would trust.

Pure: no database, no provider.
"""

import pytest

from app.evidence.spans import SpanRefusal, locate_quotation, validate_span

TEXT = "The cart must reject a quantity below one. Quantity defaults to one."
REPEATED = "The user must enter a value. The user must enter a value again."


# --- locating a quotation -------------------------------------------------------


def test_a_unique_quotation_is_located() -> None:
    outcome = locate_quotation(TEXT, "a quantity below one")

    assert outcome.located is True
    assert outcome.occurrences == 1
    assert outcome.refusal is None
    assert outcome.excerpt_from(TEXT) == "a quantity below one"
    assert TEXT[outcome.start_char : outcome.end_char] == "a quantity below one"


def test_the_span_is_half_open() -> None:
    """`end_char` is exclusive, so the slice is exactly the quotation."""
    outcome = locate_quotation(TEXT, "cart")

    assert outcome.start_char == 4
    assert outcome.end_char == 8, "exclusive end: 8 - 4 == len('cart')"
    assert TEXT[4:8] == "cart"


def test_a_quotation_at_the_very_start_and_end_is_located() -> None:
    assert locate_quotation(TEXT, "The").start_char == 0
    tail = locate_quotation(TEXT, "to one.")
    assert tail.end_char == len(TEXT)


def test_a_quotation_absent_from_the_text_earns_no_span() -> None:
    """A paraphrase, a translation or an invention all land here."""
    outcome = locate_quotation(TEXT, "a quantity below two")

    assert outcome.located is False
    assert outcome.refusal is SpanRefusal.NOT_FOUND
    assert outcome.excerpt_from(TEXT) is None


def test_a_repeated_quotation_is_ambiguous_and_refused() -> None:
    """Choosing the first occurrence would be a guess presented as a fact."""
    outcome = locate_quotation(REPEATED, "The user must enter a value")

    assert outcome.located is False
    assert outcome.refusal is SpanRefusal.AMBIGUOUS
    assert outcome.occurrences == 2


def test_a_longer_quotation_can_disambiguate_a_repeated_phrase() -> None:
    """The caller's remedy for ambiguity is more context, not a coin toss."""
    outcome = locate_quotation(REPEATED, "The user must enter a value again")

    assert outcome.located is True
    assert outcome.excerpt_from(REPEATED) == "The user must enter a value again"


@pytest.mark.parametrize("quote", [None, "", "   ", "\n\t"])
def test_an_empty_candidate_is_refused(quote: str | None) -> None:
    outcome = locate_quotation(TEXT, quote)
    assert outcome.refusal is SpanRefusal.EMPTY_QUOTE
    assert outcome.located is False


def test_whitespace_differences_are_tolerated() -> None:
    """The one equivalence ingestion already applies, and only that one.

    Adapters collapse runs of whitespace, so a quotation whose spacing differs
    from the stored text is the same quotation. The span returned covers the
    text as stored, not as quoted.
    """
    stored = "Quantity   must\nbe at least one."
    outcome = locate_quotation(stored, "Quantity must be at least one.")

    assert outcome.located is True
    assert outcome.excerpt_from(stored) == stored


@pytest.mark.parametrize(
    "quote",
    [
        "the cart must reject",  # case differs
        "a quantity below 1",  # digit for word
        "a quantity, below one",  # punctuation added
    ],
)
def test_nothing_but_whitespace_is_normalised(quote: str) -> None:
    """Case, digits and punctuation change what the source said."""
    assert locate_quotation(TEXT, quote).located is False


def test_a_regex_in_the_quotation_is_treated_as_literal_text() -> None:
    """A candidate is data, never a pattern."""
    stored = "Prices match the pattern ^[0-9]+\\.[0-9]{2}$ exactly."
    outcome = locate_quotation(stored, "^[0-9]+\\.[0-9]{2}$")

    assert outcome.located is True
    assert outcome.excerpt_from(stored) == "^[0-9]+\\.[0-9]{2}$"


# --- Unicode --------------------------------------------------------------------


def test_offsets_are_code_points_not_bytes() -> None:
    """A multi-byte character counts as one, which is what Python slicing means."""
    stored = "Le prix est 12€ pour l'article"
    outcome = locate_quotation(stored, "12€")

    assert outcome.located is True
    assert outcome.end_char - outcome.start_char == 3, "three characters, five bytes"
    assert stored[outcome.start_char : outcome.end_char] == "12€"


def test_non_latin_text_is_located_unchanged() -> None:
    stored = "பயனர் சரியான மின்னஞ்சலை உள்ளிட வேண்டும்"
    outcome = locate_quotation(stored, "சரியான மின்னஞ்சலை")

    assert outcome.located is True
    assert outcome.excerpt_from(stored) == "சரியான மின்னஞ்சலை"


def test_a_combining_character_is_not_folded_away() -> None:
    """Two spellings of the same glyph are different text, and stay so.

    Normalising them would mean the stored offset depended on which
    normalisation form happened to be applied, and a client slicing the stored
    text would then highlight the wrong characters.
    """
    composed = "café au lait"
    decomposed = "café au lait"

    assert locate_quotation(composed, "café").located is True
    assert locate_quotation(composed, "café").located is False
    assert locate_quotation(decomposed, "café").located is False


# --- validating a span against stored text --------------------------------------


def test_a_span_inside_the_text_is_valid() -> None:
    assert validate_span(TEXT, 4, 8) is True
    assert validate_span(TEXT, 0, len(TEXT)) is True, "the whole segment"


def test_no_span_is_valid() -> None:
    """A segment-level reference has nothing to validate."""
    assert validate_span(TEXT, None, None) is True


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (4, None),  # half specified
        (None, 8),
        (-1, 8),  # negative
        (8, 8),  # empty
        (9, 8),  # reversed
        (0, len(TEXT) + 1),  # past the end
        (len(TEXT), len(TEXT) + 5),  # entirely past the end
    ],
)
def test_an_unusable_span_is_refused(start: int | None, end: int | None) -> None:
    assert validate_span(TEXT, start, end) is False


def test_a_span_created_against_longer_text_becomes_invalid() -> None:
    """The stale case: the source was edited after the reference was made.

    Clamping it would highlight the wrong words, which is worse than showing no
    highlight at all — so it is refused here and reported as `stale` by the
    resolver.
    """
    was = "The cart must reject a quantity below one, as agreed in review."
    outcome = locate_quotation(was, "as agreed in review")
    assert outcome.located is True

    now = "The cart must reject a quantity below one."
    assert validate_span(now, outcome.start_char, outcome.end_char) is False


# --- intermediate evidence identifiers ------------------------------------------
#
# `TranscriptEvidence.evidence_id` is used while reconciling chunks, and the
# report before this one asked whether it should survive into the persisted
# flow. The answer is in its own field description — "Stable within one
# extraction call; re-minted on merge" — and `merge_evidence` does exactly that:
# it re-mints the id from the item's position so a merged set does not depend on
# what the extractor happened to name things.
#
# So the id is a *temporary* identifier for intermediate model output, not a
# key. Persisting it in an artifact would record something that is not stable
# across a merge, a resume or a re-run, and a reviewer following it later would
# find nothing. What is stable, and what the merge deliberately preserves, is
# the union of `source_refs` — which is why the resolver traces evidence through
# `segment_id` and never through an evidence id.


def test_merging_re_mints_evidence_ids_but_preserves_every_citation() -> None:
    """The reason evidence ids are not persisted, demonstrated rather than claimed."""
    from app.flow.transcript import (
        EvidenceCategory,
        EvidenceStanding,
        TranscriptEvidence,
        TranscriptEvidenceBatch,
        merge_evidence,
    )
    from app.schemas.enums import SourceConfidence
    from app.schemas.source import SourceRef

    def finding(evidence_id: str, segment: str) -> TranscriptEvidence:
        return TranscriptEvidence(
            evidence_id=evidence_id,
            category=EvidenceCategory.VALIDATION,
            standing=EvidenceStanding.CONFIRMED,
            normalized_statement="The email field must reject a missing domain.",
            source_refs=[SourceRef(segment_id=segment, confidence=SourceConfidence.EXPLICIT)],
        )

    # The same requirement, stated in two chunks under two different ids - which
    # is what overlap produces.
    first = TranscriptEvidenceBatch(evidence=[finding("EV-7", "seg_aaaaaa_0001")])
    second = TranscriptEvidenceBatch(evidence=[finding("EV-2", "seg_aaaaaa_0014")])

    merged = merge_evidence([first, second])

    assert len(merged) == 1, "one requirement, not two"
    # The id of neither input survived: it is positional after a merge, so it
    # cannot be a durable reference to anything.
    assert merged[0].evidence_id not in {"EV-7", "EV-2"}
    # Both citations did, which is the relationship that actually resolves.
    assert merged[0].segment_ids == frozenset({"seg_aaaaaa_0001", "seg_aaaaaa_0014"})


def test_a_merge_does_not_downgrade_an_explicit_citation() -> None:
    """Provenance survives reconciliation: a union never weakens a claim."""
    from app.flow.transcript import (
        EvidenceCategory,
        EvidenceStanding,
        TranscriptEvidence,
        TranscriptEvidenceBatch,
        merge_evidence,
    )
    from app.schemas.enums import SourceConfidence
    from app.schemas.source import SourceRef

    def finding(confidence: SourceConfidence, reason: str | None) -> TranscriptEvidence:
        return TranscriptEvidence(
            evidence_id="EV-1",
            category=EvidenceCategory.VALIDATION,
            standing=EvidenceStanding.CONFIRMED,
            normalized_statement="Quantity must be at least one.",
            source_refs=[
                SourceRef(
                    segment_id="seg_aaaaaa_0001",
                    confidence=confidence,
                    inference_reason=reason,
                )
            ],
            inference_reason=reason,
        )

    explicit = TranscriptEvidenceBatch(evidence=[finding(SourceConfidence.EXPLICIT, None)])
    inferred = TranscriptEvidenceBatch(
        evidence=[finding(SourceConfidence.INFERRED, "implied by the next turn")]
    )

    merged = merge_evidence([explicit, inferred])

    assert len(merged) == 1
    kept = merged[0].source_refs[0]
    assert kept.confidence is SourceConfidence.EXPLICIT, (
        "the first citation of a segment wins, so a duplicate cannot weaken it"
    )
