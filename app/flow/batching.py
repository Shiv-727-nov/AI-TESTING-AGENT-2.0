"""Bounded, evidence-aware batching for a long walkthrough (F2).

The staged capture path makes three kinds of call. Stage 1b already scales — it
asks for one screen's actions at a time — but stage 1 and stage 2 each sent the
*whole* segment catalogue in one call, so both failed outright above
`flow_max_segments`. This module is what makes those two calls look like the
third: bounded units, each small enough to answer, with nothing dropped.

**The unit is the observed screen, not a span of time or of segments.** Screen
identity is already the organising principle of `app.flow.completeness`: stage
1's output is one `Screen` per observed screen, and a screen's observations are
a closed set. Splitting a screen across two calls would mean asking twice about
one screen from half its evidence each time, so a screen is never split. Nothing
here reads a URL pattern, a page name, a selector or a workflow: a batch is
decided by counting what each screen carries.

**Bounded in three dimensions, for the reason `app.flow.transcript.chunk_segments`
already is.** `max_chars` bounds what a call must read; `max_segments` bounds how
many observations it must answer about; `max_elements` bounds how much it must
*write*, which is what the output ceiling actually constrains. A capture of many
tiny screens exhausts the second while leaving the first untouched, and one of
few enormous screens does the opposite. Whichever bound the next screen would
breach closes the batch.

**Why the third bound.** A segment count measures the question, not the answer.
`app.flow.completeness` requires an element for every recorded control, so stage
1's answer is sized by the screens' control inventory - and that is independent
of how many observations recorded it. A 108-segment capture of a content-dense
application recorded 384 controls over 16 screens and so asked one call for 384
fully-cited elements; it came back with 46, complete and un-truncated, and was
refused. Neither of the first two bounds could see that demand, because neither
counts what has to be written.

**An oversized screen is its own batch.** A screen whose own evidence exceeds a
whole batch's bound cannot be made to fit, and treating it as atomic is what
would make a prompt unbounded — the defect this module also exists to close. It
gets a batch to itself, and `plan_group_batches` then splits *its* stage-1b call
by interaction group. A group is never split either, because a group is one fact
and answering it from part of its evidence is what `check_interaction_coverage`
rejects.

**Deterministic and total.** Screens keep their recorded order, every screen is
in exactly one batch, every segment is in exactly one screen's set, and the size
rule has no branch on how large the capture is — forty screens and four hundred
are planned by the same code on the same terms.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from app.flow.completeness import InteractionGroup, SourceEvidence
from app.schemas.source import SourceSegment

__all__ = [
    "DEFAULT_BATCH_MAX_CHARS",
    "DEFAULT_BATCH_MAX_ELEMENTS",
    "DEFAULT_BATCH_MAX_SEGMENTS",
    "DEFAULT_GROUP_BATCH_MAX_CHARS",
    "DEFAULT_GROUP_BATCH_MAX_SEGMENTS",
    "CoverageLedger",
    "GroupBatch",
    "ScreenBatch",
    "plan_group_batches",
    "plan_screen_batches",
]

#: How many segments one stage-1 call may be asked about. Deliberately well
#: under `flow_max_segments`: that is a refusal threshold for a whole
#: reconstruction, while this is the size at which a call reliably answers. The
#: two smallest captures that ever succeeded carried 5 and 14 segments; 60 is
#: chosen as a working batch an order of magnitude above those and an order of
#: magnitude below the cap.
DEFAULT_BATCH_MAX_SEGMENTS = 60

#: And how much text, for the dimension a segment count does not bound. A
#: screen observation can carry 400 characters of visible page text, so sixty of
#: them is already a large read.
DEFAULT_BATCH_MAX_CHARS = 24_000

#: And how many elements one stage-1 call may be asked to write, which is the
#: dimension the output ceiling binds. Measured rather than chosen: a rejected
#: stage-1 answer on record wrote 46 elements and 33 actions in 30,733
#: characters, or about 390 characters - near 100 tokens - per claim. Sixty
#: elements is therefore some 23,000 characters of answer, which sits inside
#: `flow_stage1_max_output_tokens` (32,000) alongside even the worst thinking
#: spend that setting is sized from (11,382). A working batch size in the same
#: spirit as `DEFAULT_BATCH_MAX_SEGMENTS`, not a refusal threshold: a single
#: screen carrying more controls than this is still answered in one call,
#: because a screen is never split.
DEFAULT_BATCH_MAX_ELEMENTS = 60

#: The same pair for one oversized screen's stage-1b call, split by group.
DEFAULT_GROUP_BATCH_MAX_SEGMENTS = 120
DEFAULT_GROUP_BATCH_MAX_CHARS = 32_000


@dataclass(frozen=True)
class ScreenBatch:
    """One stage-1 call: a whole number of observed screens.

    `index` is the batch's position, which is also its stable identity for a
    checkpoint — planning is deterministic, so the same capture and the same
    bounds always produce the same batch at the same index.

    `neighbour_keys` is the screen keys of the batches either side. Identity
    only, never their segments: a transition out of this batch has to be
    expressible, and naming the screen it leads to is enough for that without
    resending evidence that another call is already answering about.
    """

    index: int
    screen_keys: tuple[str, ...]
    segment_ids: tuple[str, ...]
    neighbour_keys: tuple[str, ...] = ()
    #: True when this batch is one screen that could not fit a shared batch.
    oversized: bool = False
    #: How many elements this batch's screens oblige stage 1 to write: the sum
    #: of their recorded control counts. Carried so a caller can report, and a
    #: test can assert, the dimension the plan was bounded on, rather than
    #: recomputing it from evidence the batch itself does not hold.
    element_demand: int = 0

    @property
    def segment_count(self) -> int:
        return len(self.segment_ids)

    def covers(self, segment_id: str) -> bool:
        return segment_id in self.segment_ids


@dataclass(frozen=True)
class GroupBatch:
    """One stage-1b call for part of an oversized screen's interactions.

    A whole number of interaction groups, so every group is answered from all of
    its evidence. `index` is its position within that screen's own sequence of
    calls.
    """

    index: int
    screen_key: str
    groups: tuple[InteractionGroup, ...]
    segment_ids: tuple[str, ...]

    @property
    def segment_count(self) -> int:
        return len(self.segment_ids)


@dataclass
class CoverageLedger:
    """Which batch and which claims account for every recorded segment.

    The artifact that proves a batched reconstruction dropped nothing. It is
    built from the plan — so a segment missing from every batch is caught before
    a single provider call — and then filled in from the assembled flow, so a
    segment that was sent but never cited is caught too.

    Deliberately a record of segment IDs rather than of summarised findings: the
    whole point is that the original evidence stays addressable, so nothing here
    replaces a segment with a description of it.
    """

    #: Segment ID -> the batch indexes that were asked about it. Usually one;
    #: more than one only where a segment is legitimately shared as context.
    batches: dict[str, tuple[int, ...]] = field(default_factory=dict)
    #: Segment ID -> the IDs of the claims that cite it, once the flow exists.
    claims: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_batches(cls, batches: Iterable[ScreenBatch]) -> "CoverageLedger":
        ledger: dict[str, list[int]] = {}
        for batch in batches:
            for segment_id in batch.segment_ids:
                ledger.setdefault(segment_id, []).append(batch.index)
        return cls(batches={key: tuple(value) for key, value in ledger.items()})

    def record_claim(self, segment_id: str, claim_id: str) -> None:
        existing = self.claims.get(segment_id, ())
        if claim_id not in existing:
            self.claims[segment_id] = (*existing, claim_id)

    def planned(self) -> frozenset[str]:
        return frozenset(self.batches)

    def cited(self) -> frozenset[str]:
        return frozenset(self.claims)

    def unplanned(self, expected: Iterable[str]) -> tuple[str, ...]:
        """Segments the plan never put in any batch. Must always be empty."""
        return tuple(sorted(frozenset(expected) - self.planned()))

    def uncited(self, expected: Iterable[str]) -> tuple[str, ...]:
        """Segments that were sent but that no claim ended up citing."""
        return tuple(sorted(frozenset(expected) - self.cited()))

    def to_summary(self) -> dict[str, object]:
        """Counts for `processing_runs.input_summary`.

        IDs are not included: the full mapping is large and the ledger's purpose
        in the stored record is to state that coverage was complete, which these
        counts do. A failure reports the missing IDs in its own problem list.
        """
        return {
            "segments_planned": len(self.batches),
            "segments_cited": len(self.claims),
            "batch_count": len({index for value in self.batches.values() for index in value}),
        }


def _screen_segments(
    evidence: SourceEvidence, segments: Sequence[SourceSegment]
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Screen key -> its own segment IDs, and screen key -> their total chars.

    A segment belongs to the screen its observation names, which is the key
    `SourceEvidence` already folded. A segment carrying no recognised screen is
    left out of every screen's set and reported by the caller rather than
    silently attached to one.
    """
    by_screen: dict[str, list[str]] = {key: [] for key in evidence.screens}
    chars: dict[str, int] = {key: 0 for key in evidence.screens}
    owner = _segment_owner(evidence)
    for segment in segments:
        key = owner.get(segment.segment_id)
        if key is None:
            continue
        by_screen.setdefault(key, []).append(segment.segment_id)
        chars[key] = chars.get(key, 0) + len(segment.text)
    return by_screen, chars


def _segment_owner(evidence: SourceEvidence) -> dict[str, str]:
    """Segment ID -> the canonical screen key it was recorded on."""
    owner: dict[str, str] = {}
    for key, segment_ids in evidence.screens.items():
        for segment_id in segment_ids:
            owner[segment_id] = key
    for segment_id, key in evidence.interactions.items():
        owner[segment_id] = key
    for segment_id, endpoints in evidence.movement_screens.items():
        # A movement is accounted for by the screen it leaves, so a transition
        # is planned alongside the screen whose action causes it.
        origin, destination = endpoints
        owner[segment_id] = origin or destination
    return owner


def plan_screen_batches(
    evidence: SourceEvidence,
    segments: Sequence[SourceSegment],
    *,
    max_segments: int = DEFAULT_BATCH_MAX_SEGMENTS,
    max_chars: int = DEFAULT_BATCH_MAX_CHARS,
    max_elements: int = DEFAULT_BATCH_MAX_ELEMENTS,
) -> list[ScreenBatch]:
    """Group observed screens into bounded stage-1 units.

    Screens keep their recorded order, every screen lands in exactly one batch,
    and a screen is never split. A screen too large for a shared batch becomes a
    batch of its own, marked `oversized`, which is what stops a single unit from
    growing without bound.

    `max_elements` bounds the third dimension: how many elements the batch's
    screens oblige stage 1 to write, taken from `SourceEvidence` - one per
    recorded control, which is exactly what
    `app.flow.completeness.check_control_coverage` goes on to require. It is
    defaulted, so an existing caller plans the batches it always did unless its
    own screens were unboundedly dense.

    Raises `ValueError` on a non-positive bound, which is a caller bug rather
    than a property of any capture.
    """
    if max_segments < 1:
        raise ValueError(f"max_segments must be >= 1, got {max_segments}")
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    if max_elements < 1:
        raise ValueError(f"max_elements must be >= 1, got {max_elements}")

    by_screen, chars = _screen_segments(evidence, segments)
    # One per recorded control, from the same projection stage 1's schema floor
    # and the stage-1 prompt's checklist are built from, so the plan is bounded
    # on precisely the demand the validator will go on to make.
    elements = {key: count for key, count, _ in evidence.screen_requirements()}
    # `evidence.screens` is in observation order, which is the order a batch
    # plan has to preserve so that chronology survives batching.
    ordered_keys = [key for key in evidence.screens if key in by_screen]

    planned: list[tuple[list[str], list[str], bool]] = []
    current_keys: list[str] = []
    current_ids: list[str] = []
    current_chars = 0
    current_elements = 0

    def flush(*, oversized: bool = False) -> None:
        nonlocal current_keys, current_ids, current_chars, current_elements
        if current_keys:
            planned.append((current_keys, current_ids, oversized))
        current_keys, current_ids = [], []
        current_chars, current_elements = 0, 0

    for key in ordered_keys:
        own_ids = by_screen[key]
        own_chars = chars.get(key, 0)
        own_elements = elements.get(key, 0)
        too_many = len(own_ids) > max_segments
        too_long = own_chars > max_chars
        too_dense = own_elements > max_elements
        if too_many or too_long or too_dense:
            # Cannot share a batch with anything: give it one of its own, in
            # order, so the screens around it are unaffected. A screen is still
            # never split, so one denser than the whole bound is answered in a
            # single call and the batch says so by being `oversized`.
            flush()
            planned.append(([key], list(own_ids), True))
            continue
        would_exceed = current_keys and (
            len(current_ids) + len(own_ids) > max_segments
            or current_chars + own_chars > max_chars
            or current_elements + own_elements > max_elements
        )
        if would_exceed:
            flush()
        current_keys.append(key)
        current_ids.extend(own_ids)
        current_chars += own_chars
        current_elements += own_elements
    flush()

    batches: list[ScreenBatch] = []
    for index, (keys, ids, oversized) in enumerate(planned):
        previous = planned[index - 1][0] if index else ()
        following = planned[index + 1][0] if index + 1 < len(planned) else ()
        # The boundary screens either side, which is what a transition leaving
        # this batch needs to be able to name.
        neighbours = tuple(
            dict.fromkeys(
                ([previous[-1]] if previous else []) + ([following[0]] if following else [])
            )
        )
        batches.append(
            ScreenBatch(
                index=index,
                screen_keys=tuple(keys),
                segment_ids=tuple(ids),
                neighbour_keys=neighbours,
                oversized=oversized,
                element_demand=sum(elements.get(key, 0) for key in keys),
            )
        )
    return batches


def plan_group_batches(
    screen_key: str,
    groups: Sequence[InteractionGroup],
    texts: Mapping[str, int],
    *,
    max_segments: int = DEFAULT_GROUP_BATCH_MAX_SEGMENTS,
    max_chars: int = DEFAULT_GROUP_BATCH_MAX_CHARS,
) -> list[GroupBatch]:
    """Split one screen's interaction groups into bounded stage-1b units.

    Used only where a screen's own interactions exceed what one call should be
    asked about. A group is never split, because a group is one fact and
    `check_interaction_coverage` requires every one of its segments to be cited
    — answering it from part of its evidence cannot succeed.

    A single group larger than the bound still gets its own batch: it is the
    smallest indivisible unit there is, and the alternative is an unbounded
    prompt. The caller is told by the batch's own size that this happened.

    `texts` maps segment ID to its character length, which the caller already
    has from the segments it loaded.
    """
    if max_segments < 1:
        raise ValueError(f"max_segments must be >= 1, got {max_segments}")
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")

    batches: list[GroupBatch] = []
    current: list[InteractionGroup] = []
    current_ids: list[str] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_ids, current_chars
        if current:
            batches.append(
                GroupBatch(
                    index=len(batches),
                    screen_key=screen_key,
                    groups=tuple(current),
                    segment_ids=tuple(current_ids),
                )
            )
        current, current_ids, current_chars = [], [], 0

    for group in groups:
        own_chars = sum(texts.get(segment_id, 0) for segment_id in group.segment_ids)
        would_exceed = current and (
            len(current_ids) + len(group.segment_ids) > max_segments
            or current_chars + own_chars > max_chars
        )
        if would_exceed:
            flush()
        current.append(group)
        current_ids.extend(group.segment_ids)
        current_chars += own_chars
    flush()
    return batches
