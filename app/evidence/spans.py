"""Turning a candidate quotation into a verified character span, or refusing to.

**The contract.** A span is `(start_char, end_char)`, zero-based, half-open —
start inclusive, end exclusive — measured in Python characters of the segment's
**stored `text`**, which is the same string `app.evidence.resolver` returns as
`text`. Not the normalised text, not a re-rendered catalogue entry, not what a
prompt displayed: one string, named in one place, so an offset means the same
thing to whoever reads it.

Python indexes str by code point, so these are code-point offsets. A UI working
in UTF-16 code units (JavaScript) or grapheme clusters must translate at its own
boundary; doing that translation here would make the stored coordinate depend on
which client happened to write it.

**Why a quotation at all.** No stage stores the exact words it relied on.
`TranscriptEvidence.normalized_statement` is explicitly the extractor's own
wording "in the vocabulary of the source", not a quotation, and a walkthrough
segment's text is rendered from observations. So there was nothing to match
against, and that is why spans could not simply be computed from what already
existed. A stage that wants a precise span has to offer a candidate quotation,
and this module is what decides whether that candidate earns one.

**A candidate is evidence, not coordinates.** It is matched against the stored
text and accepted only when it occurs exactly once. Three outcomes, and the two
failures are as important as the success:

* unique match -> a verified span;
* no match -> no span, because the quotation is not in the source. A model that
  paraphrased, translated or invented gets a segment-level reference, which is
  the honest answer;
* several matches -> no span, because choosing the first occurrence would be a
  guess presented as a coordinate.

Whitespace is the one thing allowed to differ, and only in the direction the
ingestion contract already treats as equivalent: adapters collapse runs of
whitespace (`app.ingestion.normalize.collapse_lines`), so a quotation whose
spacing differs from the stored text is still the same quotation. Nothing else
is normalised — not case, not punctuation, not accents — because those change
what the source said.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

__all__ = [
    "SpanOutcome",
    "SpanRefusal",
    "apply_segment_spans",
    "localise_references",
    "locate_quotation",
    "spans_by_segment",
    "validate_span",
]


class SpanRefusal(StrEnum):
    """Why a candidate quotation did not earn a span.

    Reported rather than swallowed: "we could not place this quotation" and "we
    did not try" are different facts, and a reviewer looking at a
    segment-level-only reference deserves to know which it was.
    """

    EMPTY_QUOTE = "empty_quote"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class SpanOutcome:
    """A verified span, or the reason there is none."""

    start_char: int | None = None
    end_char: int | None = None
    refusal: SpanRefusal | None = None
    #: How many times the quotation was found. 0 or >1 both mean no span.
    occurrences: int = 0

    @property
    def located(self) -> bool:
        return self.start_char is not None and self.end_char is not None

    def excerpt_from(self, text: str) -> str | None:
        if not self.located:
            return None
        return text[self.start_char : self.end_char]


def _whitespace_tolerant(quote: str) -> re.Pattern[str]:
    """A pattern matching `quote` with any run of whitespace between its tokens.

    Built from escaped literal tokens, so nothing in the quotation is treated as
    a regex. Leading and trailing whitespace in the candidate is ignored; only
    the gaps *inside* it are made flexible, which is exactly the equivalence the
    adapters already apply when they collapse lines.
    """
    tokens = [re.escape(token) for token in quote.split()]
    return re.compile(r"\s+".join(tokens))


def locate_quotation(text: str, quote: str | None) -> SpanOutcome:
    """Find `quote` in `text` and return its span, or say why there is none.

    Exact match first, so a quotation that is already verbatim is placed without
    any tolerance applied. Only if that finds nothing is the whitespace-tolerant
    form tried, and in both cases the match must be unique.

    Uniqueness is judged with non-overlapping scanning, which is what a reader
    means by "it appears twice".
    """
    if quote is None or not quote.strip():
        return SpanOutcome(refusal=SpanRefusal.EMPTY_QUOTE)

    for candidate in (quote, quote.strip()):
        found = [match.span() for match in re.finditer(re.escape(candidate), text)]
        if len(found) == 1:
            start, end = found[0]
            return SpanOutcome(start_char=start, end_char=end, occurrences=1)
        if len(found) > 1:
            return SpanOutcome(refusal=SpanRefusal.AMBIGUOUS, occurrences=len(found))

    loose = [match.span() for match in _whitespace_tolerant(quote).finditer(text)]
    if len(loose) == 1:
        start, end = loose[0]
        return SpanOutcome(start_char=start, end_char=end, occurrences=1)
    if len(loose) > 1:
        return SpanOutcome(refusal=SpanRefusal.AMBIGUOUS, occurrences=len(loose))
    return SpanOutcome(refusal=SpanRefusal.NOT_FOUND)


def validate_span(text: str, start_char: int | None, end_char: int | None) -> bool:
    """Whether a span is a usable location within `text`.

    The check `SourceRef` cannot make: it validates that a span is well-formed —
    both offsets, non-empty, non-negative — but it does not hold the text, so it
    cannot know whether the span fits. This is where a stale span is caught: a
    reference created against an earlier revision of a segment may point past
    the end of the text now stored, and highlighting that would show the wrong
    words or crash a client.

    A reference with no span is valid; it simply has nothing to validate.
    """
    if start_char is None and end_char is None:
        return True
    if start_char is None or end_char is None:
        return False
    if start_char < 0 or end_char <= start_char:
        return False
    return end_char <= len(text)


# --- turning candidates into stored spans ---------------------------------------
#
# The two steps a stage actually performs. `localise_references` runs where the
# evidence was produced, because that is the only place that holds both the
# candidate quotation and the segment it belongs to. `apply_segment_spans` runs
# at the end, because the claims that reach the persisted artifact are written by
# a *later* call that never saw a quotation: transcript synthesis asks the model
# for a fresh `FlowDraft` citing segment ids, so a span derived during extraction
# has to be carried across by segment rather than by object identity.


def localise_references(
    references: Sequence[Any], texts: Mapping[str, str]
) -> tuple[list[dict[str, Any]], dict[str, SpanRefusal]]:
    """Derive a verified span for each reference that offered a quotation.

    `references` are `SourceRef`-shaped models; `texts` maps segment id to the
    canonical stored text of the segments **supplied to that call**. A reference
    citing a segment outside that map gets no span: a quotation can only be
    checked against evidence the stage actually had, and matching it against
    something else would verify nothing.

    Returns the references as dicts, ready to re-validate, and the refusals by
    segment id so a caller can report why a localisation did not happen.

    The candidate is cleared either way. It is model-generated text and the
    durable product is the offset; keeping it would persist an unverified
    paraphrase beside the canonical source it was supposed to point at.
    """
    localised: list[dict[str, Any]] = []
    refusals: dict[str, SpanRefusal] = {}
    for reference in references:
        payload = reference.model_dump(mode="json")
        quote = payload.pop("supporting_quote", None)
        payload["supporting_quote"] = None
        text = texts.get(payload.get("segment_id", ""))
        if quote and text is not None:
            outcome = locate_quotation(text, quote)
            if outcome.located:
                payload["start_char"] = outcome.start_char
                payload["end_char"] = outcome.end_char
            elif outcome.refusal is not None:
                refusals[payload["segment_id"]] = outcome.refusal
        localised.append(payload)
    return localised, refusals


def spans_by_segment(references: Iterable[Any]) -> dict[str, tuple[int, int]]:
    """Segment id -> its one verified span, for segments that have exactly one.

    **Uniqueness again, one level up.** A segment may be cited by several
    findings, and if two of them located different spans in it there is no single
    answer to "where in this segment is the evidence" — so that segment gets
    none, for the same reason an ambiguous quotation does. Carrying the first
    would be choosing by accident.
    """
    found: dict[str, set[tuple[int, int]]] = {}
    for reference in references:
        start = getattr(reference, "start_char", None)
        end = getattr(reference, "end_char", None)
        if start is None or end is None:
            continue
        found.setdefault(getattr(reference, "segment_id", ""), set()).add((start, end))
    return {key: next(iter(value)) for key, value in found.items() if len(value) == 1}


def apply_segment_spans(
    payload: Any, spans: Mapping[str, tuple[int, int]], texts: Mapping[str, str]
) -> Any:
    """Attach known spans to references in a serialised artifact, in place.

    Walks the dumped JSON rather than the typed models, for the reason
    `app.evidence.provenance.stamp_stage` does: a reference can sit on a screen,
    an element, a validation, an action, a rule or an edge, and a function per
    container would drift as the schema grows.

    Three refusals, all deliberate:

    * a reference that **already has** a span keeps it — a later stage never
      overwrites a span an earlier one verified;
    * a segment with **no unique span** is left segment-level;
    * a span that does **not fit** the text now stored is not applied, which is
      what stops a merged or re-ingested segment from being highlighted at
      offsets measured against different words.
    """
    if isinstance(payload, list):
        for item in payload:
            apply_segment_spans(item, spans, texts)
        return payload
    if not isinstance(payload, dict):
        return payload

    is_unlocated_reference = (
        "segment_id" in payload
        and "confidence" in payload
        and payload.get("start_char") is None
        and payload.get("end_char") is None
    )
    if is_unlocated_reference:
        span = spans.get(payload["segment_id"])
        text = texts.get(payload["segment_id"])
        if span is not None and text is not None and validate_span(text, *span):
            payload["start_char"], payload["end_char"] = span

    for value in payload.values():
        apply_segment_spans(value, spans, texts)
    return payload
