"""The controls a generated case may name, read from the evidence.

**The loop this closes.** Rule 28 of the test prompt already forbade inventing
an identifier for a step's `target`: it asks for the control named as the
evidence labels it, because whether a target can be found is decided later, by
looking for it. The prompt then never said *which* names exist — so a model
with nothing to copy from wrote plausible-looking identifiers instead, and the
resolver had nothing to match them to.

Measured on the stored YouTube suite: **42 of 73 step targets named nothing the
capture recorded** — `search-input`, `search-voice`, `shorts_nav`,
`premium_nav`, `game_shows_tab` — while the recording held 240 addressable
controls under their real accessible names. Every one of those 42 steps was a
step no browser could perform.

So this builds the catalogue the prompt offers, **from the same
`EvidenceIndex` the conversion resolves against**. That shared index is the
whole point: a name this module shows the model is a name
`app.testgen.phase2.convert` can turn into a selector, and a name it does not
show is one that would have failed. The generator and the resolver cannot drift,
because there is one vocabulary and both read it from the recording.

**Absent evidence is a real answer.** A document-only project records no
controls, so the catalogue is empty and the prompt omits the section entirely —
leaving the behaviour byte-identical to what a specification-sourced project
had before this existed. The contract is the same for every project; what
differs is whether the evidence can fill it.

Pure text and data: no database, no provider, no browser.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.evidence.modality import segment_metadata
from app.schemas.source import SourceSegment
from app.testgen.phase2.evidence import EvidenceIndex

__all__ = [
    "MAX_CONTROLS_PER_SCREEN",
    "MAX_CONTROLS_TOTAL",
    "AddressableControl",
    "addressable_controls",
    "render_addressable_controls",
]

#: How many controls one screen contributes. A real capture of a dense
#: application records hundreds; a model given hundreds reads none of them, and
#: the prompt budget is finite. Twenty-five is enough to cover a screen's
#: interactive surface and short enough to be read.
MAX_CONTROLS_PER_SCREEN = 25

#: The whole catalogue's ceiling, so a thirty-screen capture cannot crowd out
#: the segments themselves.
MAX_CONTROLS_TOTAL = 150

#: An accessible name longer than this is page text that happened to be
#: computed as a name, not a label anyone would write in a test case.
MAX_NAME_LENGTH = 60

#: How many controls whose names open alike one screen may offer. A real page
#: repeats a control per row -- "Go to channel T-Series", "Go to channel Sun
#: TV", seventeen of them on one YouTube screen -- and listing them all fills
#: the screen's whole allowance with one family while Search, Guide and Shorts
#: fall off the end. Two is enough to show the shape of the family.
MAX_PER_FAMILY = 2

#: How much of a name decides which family it belongs to.
_FAMILY_PREFIX = 12

#: A name beginning with a digit states a **quantity or a duration**, not a
#: control: "10 replies", "0 minutes 3 seconds of 2 minutes 33 seconds",
#: "60 songs". Those are real recorded controls and they are useless as targets
#: — the number changes on every run, so a case naming one is a case that
#: breaks tomorrow. Excluded by shape rather than by any list of words, so the
#: rule holds for an application nobody here has seen.
_STARTS_WITH_A_NUMBER = re.compile(r"^\s*\d")


@dataclass(frozen=True, order=True)
class AddressableControl:
    """One control a case may name, and the screen it was observed on."""

    screen_key: str
    role: str
    name: str
    #: Which ground a selector would be written from — `role_name`, `test_id`,
    #: `placeholder`, `dom_id`. Carried so the rendering can stay silent about
    #: it and a test can still assert the catalogue only offers resolvable
    #: controls.
    strategy: str
    #: Whether the walkthrough actually *used* this control. A control someone
    #: interacted with is demonstrably part of the application's behaviour; one
    #: merely present on the page may be decoration. Ranked above, never
    #: filtered on — a control nobody clicked is still a legitimate target.
    interacted: bool = False


def _interacted_names(segments: Sequence[SourceSegment]) -> frozenset[str]:
    """The accessible names the walkthrough actually acted on.

    Read from the action observations the capture recorded, which is the one
    signal in the evidence that says a control *does* something.
    """
    names: set[str] = set()
    for segment in segments:
        metadata = segment_metadata(segment)
        name = metadata.get("target_name")
        if isinstance(name, str) and name.strip():
            names.add(name.strip().casefold())
    return frozenset(names)


def _useful(name: str) -> bool:
    """Whether this accessible name is worth offering as a target."""
    stripped = name.strip()
    if not stripped or len(stripped) > MAX_NAME_LENGTH:
        return False
    return not _STARTS_WITH_A_NUMBER.match(stripped)


def addressable_controls(
    segments: Sequence[SourceSegment],
    *,
    per_screen: int = MAX_CONTROLS_PER_SCREEN,
    total: int = MAX_CONTROLS_TOTAL,
) -> tuple[AddressableControl, ...]:
    """Every control the evidence records, grouped by the screen it was seen on.

    Deterministic: the same segments always produce the same catalogue, in the
    same order, so two runs of one project build byte-identical prompts.

    A control is offered only when a selector could actually be written for it
    — `Locator.strategy` answers that — which is what makes the catalogue a
    promise rather than a suggestion.
    """
    index = EvidenceIndex.from_segments(segments)
    if not index.controls_by_segment:
        return ()

    used = _interacted_names(segments)
    seen: set[tuple[str, str, str]] = set()
    by_screen: dict[str, list[AddressableControl]] = {}

    for segment in segments:
        here = index.controls_by_segment.get(segment.segment_id)
        if not here:
            continue
        screen_key = str(segment_metadata(segment).get("screen_key") or "")
        if not screen_key:
            continue
        for locator in here:
            if locator.strategy == "none" or not _useful(locator.name):
                continue
            name = locator.name.strip()
            identity = (screen_key, locator.role, name)
            if identity in seen:
                continue
            seen.add(identity)
            by_screen.setdefault(screen_key, []).append(
                AddressableControl(
                    screen_key=screen_key,
                    role=locator.role,
                    name=name,
                    strategy=locator.strategy,
                    interacted=name.casefold() in used,
                )
            )

    catalogue: list[AddressableControl] = []
    # Screens in the order they were first observed, which is the order the
    # walkthrough visited them and the order the segments are already in.
    for screen_key, found in by_screen.items():
        if len(catalogue) >= total:
            break
        room = min(per_screen, total - len(catalogue))
        catalogue.extend(_best(found, room))
    return tuple(catalogue)


def _best(controls: list[AddressableControl], room: int) -> list[AddressableControl]:
    """The `room` most useful of one screen's controls, deterministically.

    Ranked, not filtered: a control the walkthrough used first, then the
    shorter name, then alphabetically. Short wins because a label is short and
    a sentence that happened to be computed as a name is long, and because the
    short ones are what a case would actually say.
    """
    ordered = sorted(
        controls,
        key=lambda control: (
            not control.interacted,
            len(control.name),
            control.role,
            control.name,
        ),
    )
    families: dict[str, int] = {}
    chosen: list[AddressableControl] = []
    for control in ordered:
        if len(chosen) >= room:
            break
        family = control.name[:_FAMILY_PREFIX].casefold()
        if families.get(family, 0) >= MAX_PER_FAMILY:
            continue
        families[family] = families.get(family, 0) + 1
        chosen.append(control)
    # Back into a stable reading order, so the rendered section is grouped by
    # role rather than by the ranking that selected it.
    return sorted(chosen)


#: The section's own contract, stated where it is read.
_CONTRACT = (
    "These are the controls the evidence actually recorded, with the screen "
    "each was observed on. **A step's `target` is copied verbatim from this "
    "list** — the name, exactly as written, with the same spelling, spacing "
    "and capitalisation.\n\n"
    "Why verbatim: these names are what a browser answers to. A target that "
    "is not on this list resolves to nothing, and the case becomes one nobody "
    "can run. `search-input`, `shorts_nav` and `submit_btn` are invented "
    "identifiers, not names — if the control you want is not listed under the "
    "screen your case runs on, either use one that is, or write the step with "
    "`target: null` and say in the action what it acts on.\n\n"
    "This list is not a coverage requirement. It is the closed set of names a "
    "`target` may take; which of them a case uses is decided by what the case "
    "is testing."
)


def render_addressable_controls(controls: Sequence[AddressableControl]) -> str:
    """The catalogue as prompt text, grouped under each screen."""
    if not controls:
        return ""
    lines: list[str] = [_CONTRACT, ""]
    current = ""
    for control in controls:
        if control.screen_key != current:
            current = control.screen_key
            lines.append(f"screen `{current}`")
        lines.append(f'  {control.role}: "{control.name}"')
    return "\n".join(lines)
