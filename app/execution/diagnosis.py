"""Why a case failed, in terms a reader can act on - and never more than is known.

`app.execution.mapping` answers *whose problem* a failure is: the application's
(`FAILED`), the automation's (`AUTOMATION_ERROR`), or the environment's. That
is the verdict, and it is deliberately coarse. This module answers the next
question, which a reviewer has to answer before anyone can fix anything:

    the automation could not act on the element - **why not?**

"No element matches `role=button[name="PricePrice filter"]`" is one sentence
for six different problems, and the fix is different in each. The Airbnb run
`2193343b-225e-4c23-9840-1bea9044afee` reported nine cases with that one
sentence; they were not nine instances of the same thing.

**The six causes, and what each one is evidence of.**

* `MALFORMED_LOCATOR` - the selector itself is wrong. Its accessible name
  carries the signature of a capture that read element text instead of the name
  a browser computes: a repeated prefix (`PricePrice filter`) or a run-together
  word boundary (`GuestsAdd guests`). No page can match it, and re-running will
  not help; the capture has to be re-recorded. See
  `app.walkthrough.recorder._ACCESSIBLE_NAME_SCRIPT`, which is where such a
  name stopped being produced.
* `WRONG_SCREEN` - the control is real and the case asked for it somewhere it
  was never observed: on another screen, or on this screen in a state the case
  does not reach. The capture is the evidence: a control first recorded after
  three interactions is not on the page a `goto` lands on.
* `NAVIGATION_FAILED` - the application did not go where the case went. A
  failed navigation step, or a URL assertion that did not hold.
* `ASSERTION_FAILED` - something was checked and did not hold. Split in two,
  because the difference decides whether a defect was found at all: the case's
  own `expected` is its verdict, while a mid-case inspection is a *precondition*
  the case checks on the way. A case whose inspection fails has not reached its
  own expected result, and reporting it as a product defect claims a judgement
  nobody made.
* `ELEMENT_ABSENT` - a locator that matched nothing, with none of the above
  signatures. Stated as what it is: **absent from the accessibility tree**, not
  absent from the page. A control rendered and visible is still unmatched while
  an open modal marks the rest of the document `aria-hidden`, which is exactly
  what a screenshot of a failing run can show happening.
* `ACCESSIBLE_NAME_MISMATCH` - the element is there under a different name. See
  `UNDETECTABLE_WITHOUT_RUNNER_SUPPORT`: telling this from `ELEMENT_ABSENT`
  needs the runner to report what the page *does* hold for that role, and the
  contract (`app.execution.contract`, owned by the execution service) carries
  only the count of what matched. It is named here so a reader knows the
  difference is not being claimed.

**Nothing is inferred from prose.** Every rule below reads a structured field:
the runner's failure code, a step's action and label, the dispatched payload,
or a recorded observation's metadata. A classifier that matched on an error
message would break the first time the message was reworded.

Pure: no database, no browser, no network, no clock.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.execution.contract import (
    LOCATOR_CODES,
    RUNNER_ASSERT_ACTIONS,
    RUNNER_NAVIGATE_ACTIONS,
    CaseResult,
    FailureKind,
    StepResult,
)

__all__ = [
    "UNDETECTABLE_WITHOUT_RUNNER_SUPPORT",
    "ControlEvidence",
    "Diagnosis",
    "FailureCause",
    "diagnose",
    "malformed_name",
    "observed_controls",
    "parse_role_name",
]

#: Why `ACCESSIBLE_NAME_MISMATCH` is never asserted from a result alone.
UNDETECTABLE_WITHOUT_RUNNER_SUPPORT = (
    "telling an element that is absent from a differently-named one needs the "
    "count of elements with that role alone, which the runner contract does "
    "not report; the result carries only the count that matched the whole "
    "selector, and that is zero for both"
)

#: Navigation action names, as the conversion emits them.
_NAVIGATION_ACTIONS = RUNNER_NAVIGATE_ACTIONS

#: Assertion types whose failure means the application did not move.
_URL_ASSERTIONS = frozenset({"url_contains", "url_not_contains", "url_matches", "url_match"})

#: The label the runner gives a step that evaluates the case's own `expected`.
_EXPECTATION_LABEL = "Expected"

#: Expectation types that a bare `assert` step on the same selector already
#: decides: both resolve the element and read whether it is visible.
_VISIBILITY_ASSERTIONS = frozenset({"element_visible"})

#: A Playwright role selector, which is the only locator syntax the conversion
#: emits. A CSS fallback is not parsed here: it has no accessible name, so none
#: of the name-shaped causes can apply to it.
_ROLE_SELECTOR = re.compile(r'^role=(?P<role>[a-z]+)\[name="(?P<name>.*)"\]$', re.DOTALL)

#: The shortest repeated prefix worth reporting. Two characters catch real
#: names (`II`, a roman numeral; `AA`), so the signature starts at three.
_MIN_REPEAT = 3

#: A word boundary with no separator, which is what reading `textContent`
#: across two block-level children produces.
#:
#: **On its own this matches every camel-cased brand there is** — `YouTube`,
#: `eBay`, `iPhone`, `macOS` — and saying of those that "no page will ever
#: match it and the capture has to be re-recorded" is both wrong and expensive.
#: Which matters here and not in the abstract: the other investigation running
#: beside this one is a *YouTube* Music capture. So the match is qualified by
#: `_SPANS_WORDS` below rather than used alone.
_RUN_TOGETHER = re.compile(r"(?<=[a-z])(?=[A-Z])")


#: The shortest left-hand part of a joined word worth treating as a label.
#: `You`, `e`, `i`, `mac`, `Fed` and `Pay` are all shorter, which is what keeps
#: `YouTube`, `eBay`, `iPhone`, `macOS`, `FedEx` and `PayPal` out.
_MIN_JOINED_LABEL = 4


def _spans_words(text: str, at: int) -> bool:
    """Whether a run-together boundary joins two *labels* rather than one word.

    Two conditions, both on the whitespace token the boundary falls inside —
    not on the whole name, which was the first attempt and is wrong: the space
    in `YouTube Music` is outside the joined word and says nothing about it.

    * the part before the boundary is at least `_MIN_JOINED_LABEL` long, which
      a control label is and the first syllable of a camel-cased product name
      generally is not;
    * the name continues past the joined token, because the defect concatenates
      a label with the *start* of the next one — `Guests` + `Add` + ` guests`,
      `English` + `United` + ` States` — whereas a product name standing alone
      has nothing after it.

    **What this cannot do is separate every case, and it is not pretended
    otherwise.** `LinkedIn Learning` satisfies both conditions and is a real
    name; `WhoAdd guests` satisfies neither and is a real defect. Shape alone
    does not decide this, which is why two other things carry the weight: a
    recorded cross-screen fact overrides the signature in
    `_locator_diagnosis`, and `malformed_name`'s wording stops short of
    claiming the name cannot exist.

    Two single-word labels run together (`Save` + `Cancel` -> `SaveCancel`) are
    therefore not claimed either. Such a case falls through to
    `ELEMENT_ABSENT`, which states what is known and nothing more — the right
    direction to be wrong in, since the alternative tells someone to re-record
    a capture that is fine.
    """
    start = text.rfind(" ", 0, at) + 1
    end = text.find(" ", at)
    if end == -1:
        # The joined token runs to the end of the name, so nothing follows it.
        return False
    return at - start >= _MIN_JOINED_LABEL


def _repeat_is_label_shaped(unit: str) -> bool:
    """Whether a doubled `unit` looks like a repeated *label*, not a syllable.

    The defect doubles an element's visible label, and a label is capitalized
    or multi-word: `Homes`, `Price`, `Type of place`. Plenty of ordinary words
    are their own first half doubled — `cancan`, `murmur`, `tartar`, `bonbon`,
    `pawpaw` — and every one of them is lowercase and space-free.

    What this cannot separate is a doubled capitalized word that is genuinely
    somebody's name: `TomTom` has the same shape as `HomesHomes`. Nothing in a
    string can tell those apart, so the signature is reported and
    `malformed_name`'s wording stops short of certainty rather than pretending
    otherwise.
    """
    return bool(unit) and (unit[0].isupper() or " " in unit)


class FailureCause(StrEnum):
    """What a failed case is evidence of. Additive: the verdict is unchanged."""

    MALFORMED_LOCATOR = "malformed_locator"
    WRONG_SCREEN = "wrong_screen"
    ACCESSIBLE_NAME_MISMATCH = "accessible_name_mismatch"
    ELEMENT_ABSENT = "element_absent"
    NAVIGATION_FAILED = "navigation_failed"
    ASSERTION_FAILED = "assertion_failed"
    #: The result does not say. Recorded rather than guessed.
    UNDETERMINED = "undetermined"


@dataclass(frozen=True)
class Diagnosis:
    """One cause, the sentence that explains it, and what supports it."""

    cause: FailureCause
    detail: str
    #: Structured facts the cause was read from - a selector, a step label, a
    #: segment id. Never prose, so a reader can check the reasoning.
    evidence: tuple[str, ...] = ()
    #: True when the case's own expected result was never evaluated, whatever
    #: else happened. A reviewer must not read such a case as a judgement.
    objective_unverified: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"cause": self.cause.value, "detail": self.detail}
        if self.evidence:
            payload["evidence"] = list(self.evidence)
        if self.objective_unverified:
            payload["objective_unverified"] = True
        return payload


@dataclass(frozen=True)
class ControlEvidence:
    """Where a capture observed one control, and after how much.

    `first_position` is how many interactions were recorded on that screen
    before this control was first seen. Zero means it was there when the screen
    was described, which is the only state a `goto` reaches.
    """

    screen_keys: frozenset[str] = frozenset()
    segment_ids: tuple[str, ...] = ()
    first_position: int = 0


def parse_role_name(selector: str | None) -> tuple[str, str] | None:
    """`(role, name)` for a role selector, or `None` for anything else."""
    match = _ROLE_SELECTOR.match((selector or "").strip())
    if match is None:
        return None
    return match.group("role"), match.group("name").replace('\\"', '"')


def malformed_name(name: str) -> str:
    """The capture signature this accessible name carries, or `""`.

    Two signatures, both of which `textContent` produces constantly and a
    browser's own name computation does not:

    * a prefix immediately repeated - `Homes` + `Homes`, `Price` + `Price
      filter` - which is a label repeated for screen readers and read twice;
    * a word boundary with no separator - `Guests` + `Add guests` - which is two
      block-level children run together.

    **A signature, never a proof, and narrowed so it is worth acting on.**
    Both rules match strings a page may legitimately hold, so each is qualified
    by a second condition that keeps the common false positives out:
    `_repeat_is_label_shaped` for the first, `_spans_words` for the second. See
    those two for what is deliberately *not* reported, and why erring toward
    silence is right here — the caller turns a hit into "the capture has to be
    re-recorded", which is the wrong thing to tell someone whose capture is
    fine.

    **Nothing is rewritten.** This returns a description of what it matched and
    the name is passed through untouched everywhere. No stage de-duplicates an
    accessible name, because `PricePrice filter` and `Price filter` are not
    distinguishable from names a page really has — see
    `tests/test_execution_diagnosis.py` for the repeated-word names this is
    required to stay silent about.
    """
    text = name.strip()
    if not text:
        return ""

    for size in range(len(text) // 2, _MIN_REPEAT - 1, -1):
        unit = text[:size]
        if unit == text[size : size * 2] and _repeat_is_label_shaped(unit):
            return f"the prefix {unit!r} is immediately repeated"

    for match in _RUN_TOGETHER.finditer(text):
        at = match.start()
        if _spans_words(text, at):
            return f"{text[:at]!r} and {text[at:]!r} run together with no separator"
    return ""


def observed_controls(segments: Iterable[Any]) -> dict[tuple[str, str], ControlEvidence]:
    """`(role, name)` -> where the capture observed it.

    Read from the metadata `app.ingestion.walkthrough` writes: a screen
    observation's `controls`, and an action observation's `target_role` and
    `target_name`. A source with no such metadata - a specification, a
    transcript - simply contributes nothing, and every cause that needs this
    index is then not reported rather than guessed at.
    """
    found: dict[tuple[str, str], ControlEvidence] = {}
    interactions: dict[str, int] = {}

    for segment in segments:
        metadata = getattr(segment, "metadata", None)
        if not isinstance(metadata, Mapping):
            continue
        screen_key = metadata.get("screen_key")
        screen = screen_key if isinstance(screen_key, str) and screen_key else ""
        position = interactions.get(screen, 0)
        segment_id = str(getattr(segment, "segment_id", "") or "")

        for role, name in _pairs(metadata):
            key = (role, name)
            known = found.get(key)
            if known is None:
                found[key] = ControlEvidence(
                    screen_keys=frozenset({screen}) if screen else frozenset(),
                    segment_ids=(segment_id,) if segment_id else (),
                    first_position=position,
                )
                continue
            found[key] = ControlEvidence(
                screen_keys=known.screen_keys | ({screen} if screen else set()),
                segment_ids=(
                    (*known.segment_ids, segment_id)
                    if segment_id and segment_id not in known.segment_ids
                    else known.segment_ids
                ),
                first_position=known.first_position,
            )

        if metadata.get("observation_kind") == "action" and screen:
            interactions[screen] = position + 1

    return found


def _pairs(metadata: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The `(role, name)` pairs one observation's metadata records."""
    pairs: list[tuple[str, str]] = []
    listed = metadata.get("controls")
    if isinstance(listed, list):
        for control in listed:
            if not isinstance(control, Mapping):
                continue
            role, name = control.get("role"), control.get("name")
            if isinstance(role, str) and isinstance(name, str) and role and name:
                pairs.append((role, name))
    role, name = metadata.get("target_role"), metadata.get("target_name")
    if isinstance(role, str) and isinstance(name, str) and role and name:
        pairs.append((role, name))
    return pairs


@dataclass(frozen=True)
class _Context:
    """Everything a rule may read beside the result itself."""

    dispatched: Mapping[str, Any] = field(default_factory=dict)
    canonical: Mapping[str, Any] = field(default_factory=dict)
    observed: Mapping[tuple[str, str], ControlEvidence] = field(default_factory=dict)

    @property
    def screen_id(self) -> str:
        value = self.canonical.get("screen_id")
        return value if isinstance(value, str) else ""

    @property
    def expectations(self) -> Sequence[Any]:
        value = self.dispatched.get("expected")
        return value if isinstance(value, list) else []


def diagnose(
    result: CaseResult,
    *,
    dispatched: Mapping[str, Any] | None = None,
    canonical: Mapping[str, Any] | None = None,
    observed: Mapping[tuple[str, str], ControlEvidence] | None = None,
) -> Diagnosis | None:
    """Why this case failed, or `None` when it did not fail.

    `dispatched` is the runner payload the case was sent as, `canonical` the
    approved case it was converted from, and `observed` the capture's own
    record of where each control was seen. Each is optional: a cause that needs
    one it was not given is not reported, which is why a caller with less
    context gets fewer causes rather than worse ones.
    """
    if result.reported_passed:
        return None

    step = _failing_step(result)
    if step is None:
        return None

    context = _Context(
        dispatched=dispatched or {},
        canonical=canonical or {},
        observed=observed or {},
    )
    kind = result.failure_kind or FailureKind.read(step.kind)

    if _is_navigation(step):
        return Diagnosis(
            cause=FailureCause.NAVIGATION_FAILED,
            detail=(
                f"the case could not reach {_target_url(context)!r}: "
                f"{step.error or 'the navigation step failed'}"
            ),
            evidence=(f"step={step.step}", f"action={step.action}"),
            objective_unverified=True,
        )

    if kind is FailureKind.ASSERTION_FAILED:
        return _assertion_diagnosis(step, context)

    code = step.code or result.failure_code or ""
    if code in LOCATOR_CODES:
        return _locator_diagnosis(step, context, code, candidates=result.failure_candidates)

    return Diagnosis(
        cause=FailureCause.UNDETERMINED,
        detail=step.error or "the runner reported a failure without a cause",
        evidence=tuple(filter(None, (f"step={step.step}", f"code={code}" if code else ""))),
        objective_unverified=True,
    )


def _assertion_diagnosis(step: StepResult, context: _Context) -> Diagnosis:
    """A failed check, and whether it was the case's verdict or a precondition."""
    if _is_url_expectation(step, context):
        return Diagnosis(
            cause=FailureCause.NAVIGATION_FAILED,
            detail=(
                f"the application did not navigate as the case expects: "
                f"{step.error or 'the URL assertion did not hold'}"
            ),
            evidence=(f"step={step.step}",),
        )

    if step.step.startswith(_EXPECTATION_LABEL):
        return Diagnosis(
            cause=FailureCause.ASSERTION_FAILED,
            detail=(
                f"the case's expected result was evaluated and did not hold: "
                f"{step.error or 'the assertion failed'}"
            ),
            evidence=(f"step={step.step}",),
        )

    # A numbered step whose verb is an assertion verb: an inspection the
    # conversion read out of a *step*, not the case's expected result - unless
    # it is the same check, which is the shape an inspection takes when the
    # action and the expected result both name the one control.
    expectations = context.expectations
    if expectations and all(_settles(step, entry) for entry in expectations):
        return Diagnosis(
            cause=FailureCause.ASSERTION_FAILED,
            detail=(
                f"the case's expected result was evaluated and did not hold: "
                f"{step.error or 'the assertion failed'}"
            ),
            evidence=(f"step={step.step}", f"action={step.action}"),
        )

    unreached = len(expectations) > 0
    detail = (
        f"a check the case makes on the way did not hold: {step.error or 'the assertion failed'}"
    )
    if unreached:
        detail += (
            ". The case's own expected result was never evaluated, so this is "
            "not a judgement of the behaviour the case is about"
        )
    return Diagnosis(
        cause=FailureCause.ASSERTION_FAILED,
        detail=detail,
        evidence=(f"step={step.step}", f"action={step.action}"),
        objective_unverified=unreached,
    )


def _settles(step: StepResult, entry: Any) -> bool:
    """Whether this failed step is the very check that expectation states.

    True only when both name the same selector and both read visibility: a
    bare `assert` step resolves its selector and checks `is_visible()`, which
    is exactly what an `element_visible` expectation asserts. Anything else -
    a different selector, a text or URL claim, a step carrying a value - is a
    separate check, and a failure in it leaves the expectation unevaluated.
    """
    if not isinstance(entry, Mapping) or entry.get("type") not in _VISIBILITY_ASSERTIONS:
        return False
    selector = (step.selector or "").strip()
    if not selector or selector != str(entry.get("selector") or "").strip():
        return False
    return step.action.strip().lower() in RUNNER_ASSERT_ACTIONS


def _locator_diagnosis(
    step: StepResult, context: _Context, code: str, *, candidates: int | None = None
) -> Diagnosis:
    """A selector that resolved to nothing, or to too much."""
    selector = step.selector or ""
    parsed = parse_role_name(selector)

    if code == "locator_ambiguous":
        # R-R4: the runner's observed match count, where it reported one.
        matched = (
            f"{candidates} elements" if candidates and candidates > 1 else "more than one element"
        )
        return Diagnosis(
            cause=FailureCause.ACCESSIBLE_NAME_MISMATCH,
            detail=(f"{selector!r} matches {matched}, so the name does not identify one control"),
            evidence=tuple(
                filter(
                    None,
                    (
                        f"step={step.step}",
                        f"selector={selector}",
                        f"code={code}",
                        f"candidates={candidates}" if candidates is not None else "",
                    ),
                )
            ),
            objective_unverified=True,
        )

    if parsed is not None:
        role, name = parsed
        signature = malformed_name(name)
        # **A recorded fact outranks a string signature, but only a hard one.**
        #
        # `malformed_name`'s run-together rule cannot separate `Guests` +
        # `Add guests` from `YouTube` + ` Music` by shape - see `_spans_words`
        # - and on a camel-cased product name the signature is simply wrong. So
        # where the capture *positively states* that this control lives on some
        # other screen, that is what is reported: a control observed only
        # elsewhere is a fact about the recording, not an inference about
        # spelling, and a name the capture holds under this exact spelling on
        # another screen is a name the page really has.
        #
        # Deliberately only the cross-screen half of `_recorded_elsewhere`.
        # Its other half - "first seen after N interactions on this screen" -
        # is a reveal-position heuristic, and a malformed name is observed at
        # *some* position on the screen it was misread from, so letting that
        # half win would reclassify every one of the four Airbnb defects as
        # `WRONG_SCREEN`. `_elsewhere_by_screen` returns a value for the first
        # case and `None` for the second.
        if signature:
            cross_screen = _elsewhere_by_screen(role, name, context)
            if cross_screen is not None:
                return Diagnosis(
                    cause=FailureCause.WRONG_SCREEN,
                    detail=cross_screen[0],
                    evidence=(
                        f"step={step.step}",
                        f"selector={selector}",
                        *cross_screen[1],
                        f"name_signature_not_applied={signature}",
                    ),
                    objective_unverified=True,
                )
            return Diagnosis(
                cause=FailureCause.MALFORMED_LOCATOR,
                detail=(
                    f"the accessible name {name!r} carries the signature of a "
                    f"capture that read element text instead of the name a "
                    f"browser computes: {signature}. Re-running changes "
                    f"nothing — the capture has to be re-recorded. A "
                    f"page could in principle hold this name verbatim, in "
                    f"which case it did not match for some other reason - the "
                    f"signature is stated so that can be judged rather than "
                    f"assumed"
                ),
                evidence=(f"step={step.step}", f"selector={selector}"),
                objective_unverified=True,
            )

        elsewhere = _recorded_elsewhere(role, name, context)
        if elsewhere is not None:
            return Diagnosis(
                cause=FailureCause.WRONG_SCREEN,
                detail=elsewhere[0],
                evidence=(f"step={step.step}", f"selector={selector}", *elsewhere[1]),
                objective_unverified=True,
            )

    return Diagnosis(
        cause=FailureCause.ELEMENT_ABSENT,
        detail=(
            f"nothing in the page's accessibility tree matched {selector!r}. "
            f"That is not the same as the element being absent from the page: a "
            f"control that is rendered and visible is still unmatched while an "
            f"open modal marks the rest of the document aria-hidden. "
            f"{UNDETECTABLE_WITHOUT_RUNNER_SUPPORT}"
        ),
        evidence=(f"step={step.step}", f"selector={selector}", f"code={code}"),
        objective_unverified=True,
    )


def _elsewhere_by_screen(
    role: str, name: str, context: _Context
) -> tuple[str, tuple[str, ...]] | None:
    """The cross-screen half of `_recorded_elsewhere`, on its own.

    Separated because the two halves are different strengths of evidence and
    one caller needs only the stronger. "The capture observed this control, and
    never on the screen this case runs on" is a recorded fact. "It was first
    seen after N interactions" is a statement about reveal order that holds for
    a misread name too, which is why `_locator_diagnosis` lets the first
    override a name signature and not the second.
    """
    evidence = context.observed.get((role, name))
    if evidence is None:
        return None
    screen = context.screen_id
    if not (screen and evidence.screen_keys and screen not in evidence.screen_keys):
        return None
    refs = tuple(f"segment={segment_id}" for segment_id in evidence.segment_ids[:4])
    where = ", ".join(sorted(evidence.screen_keys))
    return (
        (
            f"the capture observed {name!r} only on screen(s) {where}, and "
            f"this case runs on {screen!r}. The control is real; the case "
            f"asked for it somewhere it was never seen"
        ),
        refs,
    )


def _recorded_elsewhere(
    role: str, name: str, context: _Context
) -> tuple[str, tuple[str, ...]] | None:
    """Why the capture says this control is not where the case looked.

    Two shapes, and the capture settles both:

    * the control was only ever observed on another screen — delegated to
      `_elsewhere_by_screen`, which `_locator_diagnosis` also calls on its own,
      so the rule and its wording live in one place;
    * it was observed on this screen, but only after interactions this case
      does not perform - so a `goto` does not land on it.
    """
    cross_screen = _elsewhere_by_screen(role, name, context)
    if cross_screen is not None:
        return cross_screen

    evidence = context.observed.get((role, name))
    if evidence is None:
        return None

    refs = tuple(f"segment={segment_id}" for segment_id in evidence.segment_ids[:4])

    if evidence.first_position > 0:
        return (
            (
                f"the capture first observed {name!r} after "
                f"{evidence.first_position} interaction(s) on this screen, so "
                f"it is not on the page a plain navigation lands on. The case "
                f"acts on it without performing the steps that reveal it"
            ),
            refs,
        )
    return None


def _failing_step(result: CaseResult) -> StepResult | None:
    failed = result.failed_steps
    return failed[0] if failed else None


def _is_navigation(step: StepResult) -> bool:
    return step.action.strip().lower() in _NAVIGATION_ACTIONS


def _is_url_expectation(step: StepResult, context: _Context) -> bool:
    """Whether this failed check was one of the case's URL assertions.

    Read from the dispatched payload rather than from the error text: the
    runner labels an expectation `Expected N`, and `N` indexes `expected`.
    """
    if not step.step.startswith(_EXPECTATION_LABEL):
        return step.action.strip().lower() in RUNNER_ASSERT_ACTIONS and _url_only(context)
    index = step.step[len(_EXPECTATION_LABEL) :].strip()
    if not index.isdigit():
        return False
    position = int(index) - 1
    expectations = context.expectations
    if not 0 <= position < len(expectations):
        return False
    entry = expectations[position]
    return isinstance(entry, Mapping) and entry.get("type") in _URL_ASSERTIONS


def _url_only(context: _Context) -> bool:
    """True when every expectation this case carries is about the URL."""
    expectations = context.expectations
    return bool(expectations) and all(
        isinstance(entry, Mapping) and entry.get("type") in _URL_ASSERTIONS
        for entry in expectations
    )


def _target_url(context: _Context) -> str:
    value = context.dispatched.get("url")
    return value if isinstance(value, str) else ""
