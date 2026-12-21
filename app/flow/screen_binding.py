"""Which recorded screen each reconstructed screen is about.

**The failure this exists for.** A Playwright walkthrough reconstruction was
refused with one problem:

    screens[].actions — the interaction recorded in seg_71d292_0000 on screen
    'home' is cited by no action.

Nothing had been lost. The segment was captured, normalized, persisted and
correctly typed `action` on screen `home`; `SourceEvidence.from_segments` read
it; `check_interaction_coverage` demanded it. What never happened is that any
stage-1b call *asked* about it, because the screen it belongs to was never
matched to a reconstructed screen.

**The positional contract, asserted in four places and guaranteed in none.**
Stage 1b paired the model's screens with the recorder's screen keys by list
index:

    for screen, requirement in zip(draft.screens, requirements, strict=False)

That holds only while `len(draft.screens) == len(requirements)`, in the same
order — and the stage-1 contract deliberately permits neither.
`build_stage1_model` sets `min_length` to the number of observed screens and
says, in its own docstring, that there is **no** `max_length` because "a model
describing one observed screen as two would have no way to say so and no repair
path". So extra screens are a legitimate answer. Stage 1 is also *batched*, and
each batch is asked for its own screens while stage 1b zips the concatenation
of every batch's answer against the **global** requirement list. One batch
returning a count other than its own requirement count shifts every pair after
it.

A shifted pairing does two different kinds of damage, and both are silent:

* **Evidence loss.** `strict=False` truncates, so requirements past the end of
  the draft get no stage-1b call at all. Their interactions are never asked
  for, and surface later as "cited by no action" — which blames the model for
  an omission it was never given the chance to avoid.
* **Evidence misattribution.** A screen is handed another screen's interaction
  segments together with its own element list, so the model is asked to declare
  actions for interactions on a screen whose controls it was never shown.
  `app.flow.screen_refs` shares the same positional map, so it will also cite
  screen A's observation segment on screen B — a reference that does not
  support the claim it is attached to.

**So identity is resolved from evidence, not from arithmetic.** A screen
observation *is* the record that a screen exists, and `SourceEvidence.screens`
maps each canonical recorder key to the segments that recorded it. A
reconstructed screen citing one of those segments is about that screen, whatever
position it occupies and whatever the model called it. That is a fact about the
capture rather than about the response, so it survives batching, continuation,
checkpoint recovery, re-ordering and a model that splits or merges screens.

**Three bases, strongest first** — see `BindingBasis`. Position is kept as the
last of them rather than removed: it is the documented contract, it is correct
whenever it is unambiguous, and keeping it means an aligned reconstruction binds
exactly as it did before. What changes is that it can no longer *overrule*
evidence, and can no longer claim a key some other screen has already proved it
owns.

**What this module will not do.** It never invents a key, never binds one key
to two screens, and never reports a bond it cannot name a basis for. A recorded
screen that no reconstructed screen can be shown to be about stays
`unbound_keys`, and a caller that needs it — stage 1b does, if interactions were
recorded there — must fail rather than proceed. Guessing is what produced a
reference that did not support its claim.

Pure: no database, no provider, no network, no clock.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.flow.completeness import canonical_screen_key

__all__ = [
    "BindingBasis",
    "ScreenBinding",
    "ScreenBond",
    "bind_screens",
]


class BindingBasis(StrEnum):
    """How one screen's identity was established, strongest first.

    Recorded per bond rather than aggregated, because the three are not equally
    trustworthy and a reader resolving a later complaint needs to know which
    one carried a given screen. A run whose bonds are all `position` is one
    where no screen cited its own observation, which is itself worth seeing.
    """

    #: The reconstructed screen cites a segment that recorded this screen.
    #: Evidence about the capture, so it is unaffected by ordering, batching,
    #: continuation or how many screens the model chose to return.
    CITATION = "citation"

    #: The model's own `screen_id` folds to this recorder key. Weaker than a
    #: citation — it is the model agreeing with the key it was shown rather
    #: than pointing at evidence — and still an identity claim about *this*
    #: screen, which position is not.
    SCREEN_ID = "screen_id"

    #: The key the prompt listed at this position, unclaimed by any stronger
    #: bond. The original contract, kept so an aligned reconstruction binds as
    #: it always did, and demoted so it cannot overrule the two above.
    POSITION = "position"


@dataclass(frozen=True)
class ScreenBond:
    """One reconstructed screen matched to one recorded screen key."""

    #: Index in the reconstructed screen list, so a diagnostic can address it
    #: the way every other flow problem does.
    index: int
    screen_id: str
    screen_key: str
    basis: BindingBasis

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "screen_id": self.screen_id,
            "screen_key": self.screen_key,
            "basis": self.basis.value,
        }


@dataclass(frozen=True)
class ScreenBinding:
    """The whole mapping, and everything it could not match.

    Both directions are kept because the two failures they describe are
    different work. An unbound *key* is a recorded screen nothing represents —
    evidence at risk of going unasked-for, which is the defect this module was
    written for. An unbound *screen* is a reconstruction describing something
    the capture never recorded; harmless for coverage, and worth reporting
    because it is how a model inventing a screen shows up.
    """

    bonds: tuple[ScreenBond, ...] = ()
    #: Recorded keys no reconstructed screen could be shown to be about.
    unbound_keys: tuple[str, ...] = ()
    #: Reconstructed screens matched to no recorded key, by index.
    unbound_screens: tuple[int, ...] = ()

    def key_of(self, index: int) -> str | None:
        """The recorded key this reconstructed screen is about, if known."""
        for bond in self.bonds:
            if bond.index == index:
                return bond.screen_key
        return None

    def index_of(self, screen_key: str) -> int | None:
        """Which reconstructed screen is about this recorded key, if any."""
        for bond in self.bonds:
            if bond.screen_key == screen_key:
                return bond.index
        return None

    def basis_of(self, screen_key: str) -> BindingBasis | None:
        for bond in self.bonds:
            if bond.screen_key == screen_key:
                return bond.basis
        return None

    def keys_by_position(self, count: int) -> list[str]:
        """The bound key per screen index, `""` where there is none.

        The shape `app.flow.screen_refs` takes, so a citation recovered for a
        screen is drawn from the observation of the screen it is actually
        about. Previously that list was the prompt's own ordering, which is the
        assumption this module replaces; `""` is how a screen with no
        established identity declines to borrow a neighbour's evidence.
        """
        return [self.key_of(index) or "" for index in range(count)]

    def to_dict(self) -> dict[str, Any]:
        """The run record. Ids and keys only — no page text, no source content."""
        return {
            "bonds": [bond.to_dict() for bond in self.bonds],
            "basis_counts": {
                basis.value: sum(1 for bond in self.bonds if bond.basis is basis)
                for basis in BindingBasis
                if any(bond.basis is basis for bond in self.bonds)
            },
            "unbound_keys": list(self.unbound_keys),
            "unbound_screens": list(self.unbound_screens),
        }


def _observation_owners(
    observations: Mapping[str, Iterable[str]],
) -> dict[str, str]:
    """Segment -> the one recorded key it establishes, ambiguous ones dropped.

    A segment recorded for two keys identifies neither, so it is excluded
    rather than resolved by order. In practice a screen observation belongs to
    exactly one screen; this is the guard that keeps "in practice" from being
    load-bearing.
    """
    owners: dict[str, str] = {}
    ambiguous: set[str] = set()
    for key, segment_ids in observations.items():
        for segment_id in segment_ids:
            if segment_id in owners and owners[segment_id] != key:
                ambiguous.add(segment_id)
            owners[segment_id] = key
    for segment_id in ambiguous:
        owners.pop(segment_id, None)
    return owners


def _cited_keys(screen: Any, owners: Mapping[str, str]) -> set[str]:
    """Recorded keys this screen's **own** citations establish.

    Its own `source_refs` only, never its elements' or actions'. An element
    cites the observation that listed the control and an action cites the
    interaction segment; neither is a record of *which screen this is*, and
    folding them in is how a screen that merely mentions a neighbour's control
    would come to claim the neighbour's identity.
    """
    found: set[str] = set()
    for ref in getattr(screen, "source_refs", ()) or ():
        key = owners.get(getattr(ref, "segment_id", ref))
        if key is not None:
            found.add(key)
    return found


def bind_screens(
    screens: Sequence[Any],
    observations: Mapping[str, Iterable[str]] | None = None,
    *,
    screen_keys: Sequence[str] = (),
) -> ScreenBinding:
    """Match each reconstructed screen to the recorded screen it is about.

    `observations` is `SourceEvidence.screens`: canonical recorder key -> the
    segments that recorded it. `screen_keys` is the order the prompt listed
    those keys in, used only for the weakest basis.

    Deterministic and one-to-one. Each pass claims only keys still unclaimed,
    so a stronger basis always wins and no key is bound twice. With no
    observations at all — a document or transcript reconstruction, which
    records no visits — only the positional basis can apply, which is exactly
    the behaviour those pipelines had before this existed.
    """
    owners = _observation_owners(observations or {})
    recorded = list(observations or {})
    # Keys the prompt listed that the evidence no longer knows would be a
    # caller bug rather than a model one; keep them out of the positional pass
    # so a stale list cannot mint a key.
    known = set(recorded)

    bonds: list[ScreenBond] = []
    claimed_keys: set[str] = set()
    bound_screens: set[int] = set()

    def claim(index: int, screen: Any, key: str, basis: BindingBasis) -> None:
        bonds.append(
            ScreenBond(
                index=index,
                screen_id=str(getattr(screen, "screen_id", "")),
                screen_key=key,
                basis=basis,
            )
        )
        claimed_keys.add(key)
        bound_screens.add(index)

    # 1. Citation. The only basis that is evidence about the capture.
    for index, screen in enumerate(screens):
        cited = _cited_keys(screen, owners) - claimed_keys
        # Exactly one, or it establishes nothing: a screen citing the
        # observations of two recorded screens has not said which it is, and
        # picking either would be the guess this module exists to avoid.
        if len(cited) == 1:
            claim(index, screen, next(iter(cited)), BindingBasis.CITATION)

    # 2. The model's own screen id, folded the way a recorder key is.
    for index, screen in enumerate(screens):
        if index in bound_screens:
            continue
        screen_id = str(getattr(screen, "screen_id", "") or "")
        if not screen_id:
            continue
        folded = canonical_screen_key(screen_id)
        for candidate in (screen_id, folded):
            if candidate in known and candidate not in claimed_keys:
                claim(index, screen, candidate, BindingBasis.SCREEN_ID)
                break

    # 3. Position, for whatever is left and only where it is unambiguous.
    for index, screen in enumerate(screens):
        if index in bound_screens or index >= len(screen_keys):
            continue
        key = screen_keys[index]
        if isinstance(key, str) and key in known and key not in claimed_keys:
            claim(index, screen, key, BindingBasis.POSITION)

    return ScreenBinding(
        bonds=tuple(sorted(bonds, key=lambda bond: bond.index)),
        unbound_keys=tuple(key for key in recorded if key not in claimed_keys),
        unbound_screens=tuple(index for index in range(len(screens)) if index not in bound_screens),
    )
