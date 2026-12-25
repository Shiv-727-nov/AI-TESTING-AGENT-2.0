"""The runner payload, and nothing else.

These three dataclasses are the execution artifact. They carry the evidence
behind each part so the report can cite it, and `to_dict` deliberately drops
it: a runner payload must contain only keys the runner reads, because a key it
does not read is a claim nobody checks. Diagnostics travel beside the
artifact, never inside it.

Each part also carries *what kind* of evidence it rests on - see
`app.evidence.modality`. Which segment grounds a selector and whether that
segment is a recording of the application or a description of it are different
questions, and only the first was answerable before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.evidence.modality import EvidenceModality, weakest

__all__ = ["Phase2Case", "Phase2Expectation", "Phase2Step"]


@dataclass(frozen=True)
class Phase2Step:
    """One runner step: an action, and whatever that action needs."""

    action: str
    selector: str | None = None
    value: str | None = None
    #: Segments that evidence this step. Reported, never emitted.
    source_refs: tuple[str, ...] = ()
    #: What kind of evidence the step's *target* rests on. Reported, never
    #: emitted - the runner takes a selector and has no use for its warrant,
    #: but a reviewer asking "was this control ever seen to exist?" does.
    #: `INFERRED` by default: a step built without saying is not an observation.
    modality: EvidenceModality = EvidenceModality.INFERRED
    #: Which ground the selector was written from - `role_name`, `test_id`,
    #: `placeholder`, `dom_id` or `css`. Reported, never emitted: the runner
    #: takes a selector, and a reviewer asking how brittle it is takes this.
    strategy: str = ""
    #: The flow screen this step is performed on, which for a case that
    #: navigates is not the screen the case starts on. Reported, never
    #: emitted - it is what lets a reader ask which screen a selector was
    #: resolved against, and the conversion already tracks it to resolve the
    #: step in the first place.
    screen_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        step: dict[str, Any] = {"action": self.action}
        if self.selector is not None:
            step["selector"] = self.selector
        if self.value is not None:
            step["value"] = self.value
        return step


@dataclass(frozen=True)
class Phase2Expectation:
    """One runner assertion.

    `selector` is set only where the evidence resolved a target. A runner that
    defaults an absent selector to the whole document would turn a claim about
    one element into a claim that the page exists, so the profile marks such
    assertions `needs_target` and they are not emitted without one.
    """

    type: str
    value: str
    selector: str | None = None
    source_refs: tuple[str, ...] = ()
    #: The weaker of the warrants behind the target and the value, because an
    #: assertion is only as grounded as both. A `text_contains` whose literal
    #: appears only in a specification is `document_specified`: it may well be
    #: the right assertion, and it is not evidence the page renders the string.
    modality: EvidenceModality = EvidenceModality.INFERRED
    #: Which ground this assertion's selector was written from, where it has
    #: one. Reported, never emitted.
    strategy: str = ""
    #: The screen this assertion is evaluated on - the destination of the
    #: case's last navigation, because the runner evaluates `expected` after
    #: every step has run. Reported, never emitted.
    screen_id: str = ""
    #: Attribute name for `attribute_equals` assertions, when carried separately
    #: rather than encoded as `name=value` inside `value`.
    attribute: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.type, "value": self.value}
        if self.selector is not None:
            payload["selector"] = self.selector
        if self.attribute is not None:
            payload["attribute"] = self.attribute
        return payload


@dataclass(frozen=True)
class Phase2Case:
    """One runner case, and the evidence behind its URL."""

    id: str
    name: str
    url: str
    steps: tuple[Phase2Step, ...]
    expected: tuple[Phase2Expectation, ...]
    url_source_refs: tuple[str, ...] = ()
    #: Where `url` came from: `"evidence"` when a segment records or states it,
    #: otherwise the project-level source that supplied it. A configured URL
    #: cites no segment, so without this the empty `url_source_refs` would be
    #: the only sign of the difference - and "no evidence" and "evidence we
    #: did not keep" must not read the same. Reported, never emitted.
    url_origin: str = ""
    #: The warrant behind `url`: observed for a recorded one, user-supplied for
    #: a configured fallback, document-specified for one an author wrote down.
    url_modality: EvidenceModality = EvidenceModality.INFERRED

    @property
    def modality(self) -> EvidenceModality:
        """The weakest warrant anywhere in this case.

        What a reader wants when asking how grounded a case is as a whole: one
        inferred selector among twenty observed ones is the thing that decides
        whether the run proves something about the application.
        """
        return weakest(
            self.url_modality,
            *(step.modality for step in self.steps),
            *(expectation.modality for expectation in self.expected),
        )

    def to_dict(self) -> dict[str, Any]:
        """The runner's own shape, with nothing added to it."""
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "steps": [step.to_dict() for step in self.steps],
            "expected": [expectation.to_dict() for expectation in self.expected],
        }
