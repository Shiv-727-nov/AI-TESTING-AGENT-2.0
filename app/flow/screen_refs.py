"""A screen's own citation, recovered from the evidence that records it.

**The failure this exists for.** A two-batch walkthrough reconstruction on
2026-10-25 (run `6824faa4-…`) had both stage-1 calls return complete,
un-truncated drafts and was then refused with one problem:

    screens[0] — screen carries no source_refs        (missing_refs)

The screen it names was not ungrounded in substance. It carried **64 elements
citing five valid segments** and two actions citing two more. What it did not
carry was a citation of its *own*, and the reason is in the schema rather than
in the answer: `Screen.source_refs` is `SourceRefs`, which carries
`default_factory=list`, so the field is absent from the JSON Schema's
`required` array and a constrained decoder is free to omit it.

`app.testgen.schemas.GeneratedQATestCase` records the identical mechanism on
the test-generation side — "a field with a default is not in the JSON schema's
required array, so schema-constrained decoding is free to omit it", after a run
returned fifteen QA cases with no `source_refs` at all. `ObservedScreen` had
already closed half of this for `elements` and `actions`; `source_refs` was
left open.

**Two halves, because the schema alone is not enough.** Requiring the key makes
the decoder emit it; it does not make the decoder fill it. So this module is
the other half: where a screen's citation is missing, it is recovered from
evidence that actually establishes that screen, deterministically, before the
traceability validator runs.

**What counts as establishing a screen, in order of strength:**

1. **The screen observation itself.** A walkthrough records one segment per
   visit to a screen; that segment *is* the evidence that the screen exists and
   what it was called. Cited as `explicit`, because it was observed.
2. **The screen's own elements and actions.** Where no observation is
   available — a document or a transcript records no visits — the segments its
   own children cite are what the screen is made of. Cited as `inferred`, with
   a reason, because the screen's identity is being derived from its contents
   rather than read from a record of it.

**What is never done.** No union of the whole catalogue, no reference borrowed
from a neighbouring screen, no placeholder, no invented ID. A screen with
neither an observation nor a grounded child keeps its empty list and is refused
by the validator exactly as before — an ungrounded screen is a real failure and
this module's job is to stop *misreporting* a grounded one, not to manufacture
evidence.

Everything is bounded by the caller's permitted catalogue, so a recovery can
never introduce an ID the run does not allow.

Pure: no database, no provider, no network, no clock.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.schemas.flow import Screen
from app.schemas.source import SourceRef

__all__ = [
    "DERIVED_FROM_CHILDREN",
    "ScreenGrounding",
    "ground_screen_refs",
]

#: Said on every reference derived from a screen's own contents, so a reader
#: and `app.flow.traceability` can both tell it from an observation.
DERIVED_FROM_CHILDREN = (
    "the screen itself carried no citation; this segment is cited by an element "
    "or action the model placed on this screen, so it evidences the screen's "
    "contents rather than a record of the screen being visited"
)


@dataclass(frozen=True)
class ScreenGrounding:
    """What was recovered for one screen, for the run record and diagnostics."""

    index: int
    screen_id: str
    #: "observation" or "children". Absent from the list entirely when the
    #: screen already cited something.
    source: str
    segment_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "screen_id": self.screen_id,
            "source": self.source,
            "segment_ids": list(self.segment_ids),
        }


def _child_segment_ids(screen: Screen) -> list[str]:
    """Segments this screen's own elements and actions cite, in document order.

    Deduplicated while preserving first appearance, so the same screen always
    produces the same list and a reader can follow it back to the element that
    contributed it.
    """
    found: dict[str, None] = {}
    for element in screen.elements:
        for ref in element.source_refs:
            found.setdefault(ref.segment_id, None)
    for action in screen.actions:
        for ref in action.source_refs:
            found.setdefault(ref.segment_id, None)
    return list(found)


def ground_screen_refs(
    screens: Sequence[Screen],
    *,
    screen_keys: Sequence[str] = (),
    observations: Mapping[str, Iterable[str]] | None = None,
    allowed: Iterable[str] | None = None,
) -> tuple[list[Screen], tuple[ScreenGrounding, ...]]:
    """Give every screen that lacks one a citation drawn from real evidence.

    `screen_keys` is the recorder's key per screen **by position** — the
    contract the stage-1 prompt states and `app.flow.service` already relies on
    to match actions to screens. `observations` maps such a key to the segments
    that recorded it, which is `SourceEvidence.screens`. Both are optional:
    without them, grounding falls back to the screen's own children, which is
    what a document or transcript reconstruction gets.

    `allowed` bounds every recovered ID to the catalogue this run permits. An
    observation or child reference outside it is skipped rather than cited, so
    recovery can never widen what the flow is allowed to say.

    Returns the screens — unchanged where they already cited something — and a
    record of what was recovered. Screens that could not be grounded are
    returned untouched with their empty list, for the validator to refuse.

    Deterministic: same input, same output, same order.
    """
    permitted = frozenset(allowed) if allowed is not None else None
    by_position = {index: key for index, key in enumerate(screen_keys) if isinstance(key, str)}
    recorded = {key: [segment for segment in ids] for key, ids in (observations or {}).items()}

    grounded: list[Screen] = []
    notes: list[ScreenGrounding] = []

    for index, screen in enumerate(screens):
        if screen.source_refs:
            grounded.append(screen)
            continue

        def keep(ids: Iterable[str]) -> list[str]:
            return [
                segment
                for segment in dict.fromkeys(ids)
                if permitted is None or segment in permitted
            ]

        # 1. The record of the screen itself.
        key = by_position.get(index)
        observed = keep(sorted(recorded.get(key, ()))) if key is not None else []
        if observed:
            refs = [SourceRef(segment_id=segment, confidence="explicit") for segment in observed]
            source = "observation"
        else:
            # 2. What the screen is made of.
            derived = keep(_child_segment_ids(screen))
            if not derived:
                # Nothing defensible. The validator is right to refuse it.
                grounded.append(screen)
                continue
            refs = [
                SourceRef(
                    segment_id=segment,
                    confidence="inferred",
                    inference_reason=DERIVED_FROM_CHILDREN,
                )
                for segment in derived
            ]
            source = "children"

        grounded.append(screen.model_copy(update={"source_refs": refs}))
        notes.append(
            ScreenGrounding(
                index=index,
                screen_id=screen.screen_id,
                source=source,
                segment_ids=tuple(ref.segment_id for ref in refs),
            )
        )

    return grounded, tuple(notes)
