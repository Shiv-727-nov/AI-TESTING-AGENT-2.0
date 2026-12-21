"""The conversion itself: canonical intent + evidence + capabilities -> cases.

The orchestration layer. It owns no vocabulary of its own: operations and
claims come from `intent`, what a runner can do with them from `capabilities`,
targets and URLs from `evidence`, the verdict from `readiness`, and the
output shapes from `artifact` and `report`. What is left here is the policy
that joins them, and it is deliberately small:

* read each canonical step as an `Operation`; ask the profile how this runner
  performs it; supply what that support says it needs; report what cannot be
  supplied. An operation the profile does not list is a **capability gap** -
  reported as such, never substituted with a neighbouring operation.
* read the expected result as claims; emit the ones the profile can check and
  the evidence can ground; report the rest without inventing a weaker
  assertion that would pass on any page.
* a case is emitted when its URL and *every* canonical step resolved, because a
  case missing a step performs a different test. Whether it is then *exported*
  is `readiness`' decision, not this layer's.

**Purity.** `convert_suite` reads its arguments and returns a report. It
calls no provider, touches no database, executes nothing, and produces
byte-identical output for identical input - every lookup is a dictionary or a
regex and every iteration follows the suite's own order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.evidence.modality import EvidenceModality, modality_of, weakest
from app.schemas.flow import Flow, Screen
from app.schemas.source import SourceSegment
from app.schemas.testing import QATestCase, QATestStep, TestSuite
from app.testgen.phase2.artifact import Phase2Case, Phase2Expectation, Phase2Step
from app.testgen.phase2.capabilities import PLAYWRIGHT_RUNNER, RunnerProfile
from app.testgen.phase2.evidence import (
    EvidenceIndex,
    Locator,
    LocatorIndex,
    Target,
)
from app.testgen.phase2.intent import (
    Claim,
    Operation,
    OutcomeReading,
    operation_suits_role,
    quoted_literal,
    read_field_pairs,
    read_operation_in_context,
    read_outcome,
)
from app.testgen.phase2.problems import (
    SENSITIVE_VALUE,
    ConversionProblem,
    ProblemKind,
    ResponsibleStage,
)
from app.testgen.phase2.readiness import assess
from app.testgen.phase2.report import (
    CaseOutcome,
    ConversionReport,
    ConversionStatus,
    canonical_of,
)

__all__ = ["FallbackTarget", "convert_suite"]


@dataclass(frozen=True)
class FallbackTarget:
    """A project-level URL to start a case on where the evidence states none.

    Used *only* after every evidence route has been tried, so a recorded URL
    always wins and a walkthrough-sourced suite converts exactly as it did
    before this existed. What it fixes is the other case: a suite reconstructed
    from a specification, where no segment records a URL and every case was
    therefore reported `missing_url` however the project was configured.

    `detail` names where the URL came from, in the words of the screen that
    sets it, so a case that starts on a configured URL rather than a recorded
    one says so in the report. A fallback URL cites no segment - there is no
    segment - which is why it travels as a value here rather than being faked
    into `url_source_refs`.

    `app.execution.target` is what produces one. This module takes the value
    and no session, so `convert_suite` stays pure.
    """

    url: str
    detail: str


@dataclass(frozen=True)
class _Context:
    """Everything one case's conversion resolves against."""

    case: QATestCase
    runner: RunnerProfile
    evidence: EvidenceIndex
    locators: LocatorIndex
    segments: Sequence[SourceSegment]
    url: tuple[str, tuple[str, ...]] | None
    #: Where `url` came from: `"evidence"` for a recorded or cited URL, or the
    #: fallback's own `detail` for a project-level one. Carried so the report
    #: can say which, since a configured URL cites no segment and the absence
    #: of refs would otherwise be the only clue.
    url_origin: str = ""
    #: What *kind* of evidence the URL is, which `url_origin` does not say: a
    #: URL recorded by a capture and a URL an author typed into a PDF are both
    #: `"evidence"`, and only the first is a fact about the running
    #: application.
    url_modality: EvidenceModality = EvidenceModality.INFERRED

    def problem(
        self,
        kind: ProblemKind,
        path: str,
        detail: str,
        *,
        responsible_stage: ResponsibleStage | None = None,
    ) -> ConversionProblem:
        return ConversionProblem(
            test_id=self.case.test_id,
            path=path,
            kind=kind,
            detail=detail,
            responsible_stage=responsible_stage,
        )

    def target(self, locator: Locator | None) -> Target | None:
        """A locator rendered in this runner's syntax, with its evidence.

        A runner that cannot spell this kind of target resolves nothing rather
        than being handed a string it cannot parse.

        Returns the `Target` contract rather than a `(selector, refs)` pair so
        that the locator travels with its rendering. A caller that needed to
        know how grounded a target was previously could not ask: the pair threw
        the locator away, which is how an inferred selector reached an artifact
        looking exactly like an observed one.
        """
        if locator is None:
            return None
        selector = locator.render(self.runner.locators)
        if selector is None:
            return None
        return Target(selector=selector, refs=locator.refs, locator=locator)

    def value_modality(self, value: str, refs: tuple[str, ...]) -> EvidenceModality:
        """What kind of evidence backs an asserted *value*.

        Two routes and the explicit one wins. When the claim was resolved
        against named evidence - a destination matched to a recorded screen's
        URL - those segments are the warrant. Otherwise the value came out of
        the case's own prose and the only question left is whether any cited
        segment shows the string, which is what `text_modality` answers: a
        recording that contains it is evidence the page renders it, a
        specification that contains it is not, and neither containing it means
        nothing grounds the value at all.
        """
        cited = self.evidence.segments_for(refs)
        if cited:
            return weakest(*(modality_of(segment) for segment in cited))
        return self.evidence.text_modality(value, self.segments)


def convert_suite(
    suite: TestSuite,
    flow: Flow,
    segments: Sequence[SourceSegment],
    *,
    runner: RunnerProfile = PLAYWRIGHT_RUNNER,
    fallback_target: FallbackTarget | None = None,
) -> ConversionReport:
    """Convert an approved suite for one target runner.

    `runner` is the extension point: a second profile converts the same suite
    for a different executor without touching this function. Only QA cases are
    converted - a developer case targets a function rather than a browser, so
    it is out of a UI runner's scope and is not reported as a failure to
    convert something it never described.

    `fallback_target` is the project's own target URL, used for a case whose
    evidence states none. Omitting it reproduces the evidence-only behaviour
    exactly, which is what keeps this function pure and its callers honest:
    every endpoint that converts a stored suite resolves the same target from
    the same place rather than each deciding for itself.
    """
    evidence = EvidenceIndex.from_segments(segments)
    screens = {screen.screen_id: screen for screen in flow.screens}
    return ConversionReport(
        outcomes=tuple(
            _convert_case(
                case,
                screens.get(case.screen_id),
                flow,
                evidence,
                runner,
                fallback_target,
            )
            for case in suite.qa
        ),
        runner=runner,
    )


def _convert_case(
    case: QATestCase,
    screen: Screen | None,
    flow: Flow,
    evidence: EvidenceIndex,
    runner: RunnerProfile,
    fallback_target: FallbackTarget | None = None,
) -> CaseOutcome:
    """One canonical case: mapped as far as its evidence allows, then judged."""
    problems: list[ConversionProblem] = []
    case_segments = evidence.segments_for(case.source_refs)
    recorded = _resolve_url(screen, evidence, case_segments)
    context = _Context(
        case=case,
        runner=runner,
        evidence=evidence,
        locators=LocatorIndex.build(screen, flow, evidence),
        segments=case_segments,
        url=recorded or ((fallback_target.url, ()) if fallback_target is not None else None),
        url_origin=(
            "evidence"
            if recorded is not None
            else (fallback_target.detail if fallback_target is not None else "")
        ),
        url_modality=_url_modality(recorded, evidence, fallback_target),
    )

    if context.url is None:
        problems.append(
            context.problem(
                ProblemKind.MISSING_URL,
                "url",
                "no URL is available for this case. Neither the screen's cited "
                "segments nor the case's own carry a recorded URL, and none "
                "states one in its text. A walkthrough records one; a "
                "specification has one only if its author wrote it. No "
                "project-level target is configured either, so there is nothing "
                "to fall back to: set the base URL in Execution Setup, or give "
                "the project the website URL it is written against.",
            )
        )

    steps: list[Phase2Step] = []
    for index, step in enumerate(case.steps):
        converted, step_problems = _convert_step(step, index, context)
        problems.extend(step_problems)
        steps.extend(converted)
    canonical_steps_converted = sum(
        1 for index in range(len(case.steps)) if not _failed(problems, index)
    )
    # **Runner steps the canonical case actually produced**, counted before any
    # opening navigation is inserted. Distinct from
    # `canonical_steps_converted`, which counts steps that carry no *blocking*
    # problem - a non-blocking one (an inspection nothing can address) leaves a
    # step counted there and no step here, which is the honest difference and
    # the one `case_acts_for_itself` turns on.
    own_steps = len(steps)

    expectations, outcome_problems = _convert_outcome(context)
    problems.extend(outcome_problems)
    problems.extend(_check_prerequisites(context))

    built: Phase2Case | None = None
    # **A case still needs something of its own to do.**
    #
    # Emitting `goto` + the case's assertion for a case whose every step was
    # unexpressible was tried and withdrawn, and the reason is worth keeping:
    # for a *document*-sourced suite a quoted literal is a quote of the
    # document, not evidence that the application renders it. Five ParcelPilot
    # cases became `goto` + `text_contains "fresh quote and"` - a fragment of a
    # specification sentence asserted as though it were a label - and a tier
    # that runs them would report a readiness it had not earned.
    #
    # Grounding a quoted assertion against *observed* text would make this
    # sound, and `LocatorIndex` already knows how for a walkthrough. Until an
    # assertion's value can be shown to be displayed text, a case with no
    # expressible step stays `needs_information`, which is what it is: one
    # addressable target away.
    if context.url is not None and steps:
        url, url_refs = context.url
        if not runner.navigates_implicitly and steps[0].action != _navigate_action(runner):
            # The runner does not open a page of its own accord, so without an
            # opening navigation the first interaction - or the first assertion
            # - would run against a blank page. Same URL, same evidence.
            steps.insert(
                0,
                Phase2Step(
                    action=_navigate_action(runner),
                    value=url,
                    source_refs=url_refs,
                    modality=context.url_modality,
                ),
            )
        built = Phase2Case(
            id=case.test_id,
            name=case.title,
            url=url,
            steps=tuple(steps),
            expected=tuple(expectations),
            url_source_refs=url_refs,
            url_origin=context.url_origin,
            url_modality=context.url_modality,
        )
    elif context.url is not None:
        problems.append(
            context.problem(
                ProblemKind.NO_RESOLVED_STEPS,
                "steps",
                "no step could be converted, so there is nothing for the runner "
                "to do. The canonical case is preserved and needs either a "
                "target, a value or a quoted expected text before it can be "
                "automated.",
            )
        )

    blocking = [problem for problem in problems if problem.blocks_execution]
    if built is not None and blocking:
        # Something executable did not resolve: the case is reported and not
        # emitted, because a test missing a step checks the wrong thing.
        built = None

    if built is None:
        # **Measured on runner steps the case actually produced.**
        #
        # Not `canonical_steps_converted`, which counts steps carrying no
        # *blocking* problem: once an unexpressible inspection stopped
        # blocking, that number counted a step that produced nothing, and two
        # cases moved from `unconvertible` to `partial` without anything new
        # being expressed. `own_steps` is what "some of this case mapped"
        # actually means.
        status = ConversionStatus.PARTIAL if own_steps else ConversionStatus.UNCONVERTIBLE
    else:
        status = ConversionStatus.PARTIAL if problems else ConversionStatus.CONVERTED

    assessment = assess(
        built,
        canonical_steps=len(case.steps),
        emitted_operations=canonical_steps_converted,
        own_steps=own_steps,
        problems=problems,
        vacuous_assertions=sum(
            1 for expectation in expectations if _is_vacuous(expectation, runner)
        ),
    )
    return CaseOutcome(
        test_id=case.test_id,
        status=status,
        assessment=assessment,
        case=built,
        problems=tuple(problems),
        canonical=canonical_of(case),
    )


def _failed(problems: Sequence[ConversionProblem], index: int) -> bool:
    """Whether any blocking problem belongs to the canonical step at `index`."""
    prefix = f"steps[{index}]"
    return any(
        problem.blocks_execution
        and (problem.path == prefix or problem.path.startswith(f"{prefix}."))
        for problem in problems
    )


#: The problem path for a case-level outcome that no assertion can express.
_OUTCOME_PATH = "expected_result"


def _looks_like_identifier(target: str) -> bool:
    """Whether a target is written as an element id rather than as a description.

    The distinction decides who is told. `submit-claim` is an id, and an id the
    flow declares nowhere is one the generator invented - six ParcelPilot cases
    were that. "the Name field in the order dialog" is a *description*, which
    is a legitimate thing for a case to carry and which still needs a locator;
    calling that a generation fault would be blaming the wrong stage for a
    case that is doing nothing wrong.

    A single unspaced token is an id; anything with whitespace is prose.
    """
    text = target.strip()
    return bool(text) and not any(character.isspace() for character in text)


def _navigate_action(runner: RunnerProfile) -> str:
    support = runner.performs(Operation.NAVIGATE)
    return support.action if support else ""


def _url_modality(
    recorded: tuple[str, tuple[str, ...]] | None,
    evidence: EvidenceIndex,
    fallback_target: FallbackTarget | None,
) -> EvidenceModality:
    """What kind of evidence the case's starting URL is.

    Three answers and they are genuinely different. A URL a capture recorded is
    observed: the browser was there. A URL an author wrote into a specification
    is document-specified: it is where the application is *meant* to live. A
    configured base URL is user-supplied, which is the most trustworthy of the
    three about *where to point the runner* and says nothing at all about the
    application's content - and that combination is exactly why it needs its
    own modality rather than being folded into either neighbour.
    """
    if recorded is None:
        return (
            EvidenceModality.USER_SUPPLIED
            if fallback_target is not None
            else EvidenceModality.INFERRED
        )
    cited = evidence.segments_for(recorded[1])
    if not cited:
        # A URL with no citable segment was read from text this project no
        # longer holds; `weakest` would say `INFERRED` and that is right.
        return EvidenceModality.INFERRED
    return weakest(*(modality_of(segment) for segment in cited))


def _resolve_url(
    screen: Screen | None,
    evidence: EvidenceIndex,
    case_segments: Sequence[SourceSegment],
) -> tuple[str, tuple[str, ...]] | None:
    """The URL this case starts on, traced to the evidence that states it.

    Most specific first, and every branch cites a segment: a recorded URL for
    the screen the case runs on, then a URL written in the segments that screen
    cites, then one written in the segments the case cites.
    """
    if screen is not None:
        screen_segments = evidence.segments_for(screen.source_refs)
        for segment in screen_segments:
            metadata = segment.metadata if isinstance(segment.metadata, dict) else {}
            key = metadata.get("screen_key")
            if isinstance(key, str) and key:
                recorded = evidence.url_for_screen_key(key)
                if recorded is not None:
                    return recorded
        literal = evidence.literal_url(screen_segments)
        if literal is not None:
            return literal
    return evidence.literal_url(case_segments)


# --- steps ---------------------------------------------------------------------


def _convert_step(
    step: QATestStep, index: int, context: _Context
) -> tuple[tuple[Phase2Step, ...], list[ConversionProblem]]:
    """One canonical step as runner steps, or the reasons it could not be.

    Generic by construction: the operation is read, the profile says how this
    runner performs it and what that needs, and the needs are met from the
    canonical case and the evidence. The per-operation knowledge is confined to
    `_value_for`, which knows where each kind of value comes from.
    """
    path = f"steps[{index}]"

    # What the step acts on is resolved first, because the role of that control
    # is one of the things that tells an interaction from a verification - a
    # checkbox is checked, a link is read. Resolution is a pure lookup, so
    # doing it here costs nothing for an operation that needs no target.
    locator, target_ambiguous = _declared_or_spoken(step, context)
    reading = read_operation_in_context(
        step.action,
        target_role=locator.role if locator is not None else None,
        test_data=step.test_data,
        outcomes=tuple(context.case.expected_results),
    )
    operation, verb = reading.operation, reading.verb

    if operation is None and reading.candidates:
        named = ", ".join(sorted(candidate.value for candidate in reading.candidates))
        return (), [
            context.problem(
                ProblemKind.AMBIGUOUS_OPERATION,
                path,
                f"the action {step.action!r} could mean either of: {named}. "
                f"{reading.reason.capitalize()}. Reported rather than resolved by "
                "whichever conversion happens to work - declaring the target, "
                "naming the value, or stating the expected state would settle it.",
            )
        ]

    if operation is None:
        return (), [
            context.problem(
                ProblemKind.UNSUPPORTED_ACTION,
                path,
                f"the action {step.action!r} opens with {verb!r}, which is not a "
                "verb this converter reads as any operation (navigate, enter "
                "text, click, choose, press, hover, scroll, wait, inspect). "
                "Reported rather than mapped onto a different verb.",
            )
        ]

    support = context.runner.performs(operation)
    if support is None:
        return (), [
            context.problem(
                ProblemKind.UNSUPPORTED_CAPABILITY,
                path,
                f"the action {step.action!r} is a {operation.value!r} operation, "
                f"which the {context.runner.name!r} runner does not perform. The "
                "canonical case is unaffected: another runner may, and this one "
                "is not asked to approximate it.",
            )
        ]

    # A multi-field form step is the one case where one canonical step becomes
    # several runner steps, so it is resolved before the single-step path.
    if operation is Operation.ENTER_TEXT and step.test_data is not None:
        pairs = read_field_pairs(step.test_data)
        if pairs is not None:
            return _convert_form_entry(pairs, path, support.action, context)

    value, value_refs, value_problems = _value_for(step, index, operation, path, context, locator)
    if value_problems:
        return (), value_problems

    if (
        locator is not None
        and support.accepts_target
        and not operation_suits_role(operation, locator.role)
    ):
        return (), [
            context.problem(
                ProblemKind.INCOMPATIBLE_TARGET,
                path,
                f"the action {step.action!r} is a {operation.value!r} operation and "
                f"the target it resolves to is {locator.describe()}, which is not a "
                "control that operation can be performed on. Reported rather than "
                "emitted: a structurally valid step against the wrong kind of "
                "control is a test that checks something the case never described."
                + (
                    f" The step declares the target {step.target!r}."
                    if step.target is not None
                    else ""
                ),
            )
        ]

    selector: str | None = None
    refs: tuple[str, ...] = value_refs
    # The step's warrant is its *target's*, and a step with no target has none
    # of its own - `goto` is the exception and sets it from the URL.
    modality = EvidenceModality.INFERRED
    if support.accepts_target:
        resolved = context.target(locator)
        if resolved is not None:
            selector = resolved.selector
            refs = refs or resolved.refs
            modality = resolved.locator.modality
        elif support.value_or_target and value is None:
            return (), [
                context.problem(
                    ProblemKind.MISSING_VALUE,
                    path,
                    f"the action {step.action!r} is a {operation.value!r} "
                    "operation, which this runner performs with either a value or "
                    "a target, and the case supplies neither a value in "
                    "`test_data` nor an element the evidence can locate.",
                )
            ]
        elif support.needs_target and target_ambiguous:
            return (), [
                context.problem(
                    ProblemKind.AMBIGUOUS_LOCATOR,
                    path,
                    f"the action {step.action!r} names a control that more than "
                    "one recorded control answers to, so which one to act on "
                    "would be a guess - and a guess is how a test passes "
                    "against the wrong element. Name the control as the "
                    "evidence records it, or distinguish the two in the flow.",
                )
            ]
        elif support.needs_target:
            # Three different absences, and they send a reader to three
            # different places: a step that named nothing, a name the flow
            # does not declare, and a name the flow *does* declare in a kind
            # of control no locator can address. The third one used to be
            # reported as the second, which read as a missing element.
            why = context.locators.why_unlocatable(step.target) if step.target is not None else ""
            # The stage each branch attributes the fault to, kept beside the
            # sentence that explains it so the two cannot drift apart.
            stage = ResponsibleStage.INGESTION
            if step.target is None:
                declared = (
                    "the step declares no target, and nothing in its wording "
                    "names a control the evidence records. "
                )
                # A step that names no object at all is a generated step that
                # did not say what it acts on.
                stage = ResponsibleStage.TEST_GENERATION
            elif why:
                declared = f"the step declares the target {step.target!r}, and {why}. "
                # The flow declares it, in a kind of control nothing can
                # address: the reconstruction described a container or a
                # read-only display where the case means something inside it.
                stage = ResponsibleStage.FLOW_RECONSTRUCTION
            else:
                # **Which stage is at fault, named.** A target that resolves
                # nowhere is one of two different faults owed to different
                # people, and reporting both the same way sent a reader looking
                # for missing evidence in the case where none was missing.
                on_other = context.locators.declared_on_another_screen(step.target)
                if on_other is not None:
                    declared = (
                        f"the step declares the target {step.target!r}, which the "
                        f"approved flow declares on screen {on_other!r} - not on "
                        f"{context.case.screen_id!r}, where this case runs. The "
                        "evidence exists; the case names the wrong screen, so "
                        "either its `screen_id` or its steps need correcting. "
                    )
                    stage = ResponsibleStage.TEST_GENERATION
                elif _looks_like_identifier(step.target):
                    declared = (
                        f"the step declares the target {step.target!r}, which the "
                        "approved flow declares on no screen at all and no "
                        "recorded control names. It is written as an element id, "
                        "so the generator wrote an id the flow does not have - a "
                        "generation fault rather than missing evidence, and the "
                        "step needs a target drawn from the flow's declared "
                        "elements. "
                    )
                    stage = ResponsibleStage.TEST_GENERATION
                else:
                    declared = (
                        f"the step declares the target {step.target!r}, which is "
                        "not a control the approved flow's elements or the recorded "
                        "controls name - so it is a logical target still needing a "
                        "locator, and this names what to look for. "
                    )
                    # A prose-shaped target naming no declared element: the
                    # source never recorded the control, so no later stage
                    # could have produced it.
                    stage = ResponsibleStage.INGESTION
            return (), [
                context.problem(
                    ProblemKind.MISSING_LOCATOR,
                    path,
                    f"the action {step.action!r} needs a target: {declared}"
                    "A capture records a role and an accessible name; a "
                    "specification would have to state a selector outright. A "
                    "field label mentioned only in prose is not a locator, and "
                    "neither is a description of one.",
                    responsible_stage=stage,
                )
            ]

    if support.needs_value and value is None:
        return (), [
            context.problem(
                ProblemKind.MISSING_VALUE,
                f"{path}.test_data",
                f"the action {step.action!r} is a {operation.value!r} operation, "
                "which needs a value, and the case supplies no `test_data` for "
                "it. Reported rather than converted into an operation that needs "
                "none - choosing an option and clicking are different "
                "interactions.",
            )
        ]

    if value is not None and SENSITIVE_VALUE.search(value):
        return (), [
            context.problem(
                ProblemKind.SENSITIVE_TEST_DATA,
                f"{path}.test_data",
                "the value for this step reads as a real secret, so it is not "
                "written into an exported artifact. The runner substitutes "
                "nothing, so the step is reported for a human to supply a "
                "fixture reference.",
            )
        ]

    return (
        Phase2Step(
            action=support.action,
            selector=selector if support.accepts_target else None,
            value=value if support.accepts_value else None,
            source_refs=refs,
            modality=modality,
        ),
    ), []


def _value_for(
    step: QATestStep,
    index: int,
    operation: Operation,
    path: str,
    context: _Context,
    locator: Locator | None = None,
) -> tuple[str | None, tuple[str, ...], list[ConversionProblem]]:
    """Where this operation's value comes from.

    The only per-operation knowledge in this module, and it is about *sources*
    rather than about runners: a navigation's value is a URL the evidence
    knows, an inspection's is a literal the case quoted or the element it
    named, a wait's is a duration, and everything else's is the case's own
    test data.

    `locator` is what the step resolved, passed in because an inspection has
    two sources and the target is one of them.
    """
    data = (step.test_data or "").strip()

    if operation is Operation.NAVIGATE:
        destination = _navigation_target(step, index, context)
        if destination is None:
            return (
                None,
                (),
                [
                    context.problem(
                        ProblemKind.MISSING_URL,
                        path,
                        f"the action {step.action!r} navigates, but neither the step "
                        "nor the segments this case cites name a URL or an observed "
                        "screen it could be.",
                    )
                ],
            )
        return destination[0], destination[1], []

    if operation is Operation.INSPECT:
        quoted = _quoted_in(step)
        if quoted is not None:
            return quoted, (), []
        if (step.target or "").strip() and context.target(locator) is not None:
            # The case *declared* the element to look at, and that is the
            # runner's other way of expressing an inspection: an `assert` step
            # with a selector and no text resolves the element uniquely and
            # checks that it is visible. Element-scoped, so it is not the
            # page-wide check this branch refuses, and no text is invented
            # because none is needed. The caller supplies the selector.
            #
            # **Only a declared target.** A locator read out of the step's
            # prose is not evidence about which element the step inspects, and
            # a presence check over six links resolves one of them by word
            # overlap - asserting that one would be a weaker test than the case
            # wrote, which is the substitution this package exists to refuse.
            # A declared target is resolved by element identity or not at all.
            return None, (), []
        return (
            None,
            (),
            [
                context.problem(
                    ProblemKind.UNVERIFIABLE_INSPECTION,
                    path,
                    f"the action {step.action!r} inspects or verifies something, and "
                    "names neither an element to look at nor the exact text to look "
                    "for - it quotes nothing, supplies no `test_data`, and its target "
                    "did not resolve. A runner matches a text value as a substring of "
                    "the page, so a paraphrase would assert prose the application "
                    "never renders. Reported rather than turned into a click or a "
                    "page-wide check: declare the control it inspects, quote the "
                    "expected text, or keep the case manual.",
                )
            ],
        )

    if operation is Operation.WAIT:
        return (data if data.isdigit() else None), (), []

    return (step.test_data if step.test_data else None), (), []


def _quoted_in(step: QATestStep) -> str | None:
    """The literal this step quotes, in its action or in its data."""
    return quoted_literal(f"{step.action} {step.test_data or ''}")


def _navigation_target(
    step: QATestStep, index: int, context: _Context
) -> tuple[str, tuple[str, ...]] | None:
    """Where a navigation step goes, from its own words or the case's screen.

    A URL the step states wins; then an observed screen the step names; then,
    for an opening step only, the URL the case already resolved - which is the
    screen the canonical case says it starts on. A navigation in the middle of
    a case that names nowhere is reported, because the start URL is not where
    it was going.
    """
    spoken = f"{step.action} {step.test_data or ''}"
    stated = context.evidence.destination_in(spoken)
    if stated is not None:
        if stated[0].startswith(("http://", "https://")):
            return stated
        named = context.evidence.url_for_screen_key(stated[0])
        if named is not None:
            return named
    if index == 0 and context.url is not None:
        # An opening navigation goes where the canonical case says it starts,
        # which `_resolve_url` already traced to evidence.
        return context.url
    return None


def _declared_or_spoken(step: QATestStep, context: _Context) -> tuple[Locator | None, bool]:
    """What this step acts on, and whether the answer was ambiguous.

    **A declared target is resolved as a declared target, or not at all.**
    `step.target` is the canonical statement of what the step acts on, and
    `LocatorIndex.declared` resolves it by element identity, then by exact
    name, then as the longest whole phrase it contains. If none of those finds
    a control, the step has no target - it does *not* fall back to reading the
    action's prose. That fallback is what exported `target='add-to-cart-link'`
    as a click on the `Cart` link: the declared target failed to resolve, the
    sentence mentioned a cart, and a different control was easy to find. A case
    cannot make a control locatable by describing it, and it cannot be given a
    different control because the one it named is missing.

    The prose reading remains for a step that declares **no** target - every
    case written before the field existed, and one that legitimately names its
    control only in its action.
    """
    if step.target is not None:
        return context.locators.declared(step.target)

    found, ambiguous = context.locators.in_prose(step.action)
    if found is not None or ambiguous:
        # Two different controls answering to one name is not a tie to break:
        # guessing between them is how a test passes against the wrong element.
        return found, ambiguous
    return context.evidence.literal_selector(context.segments), False


def _convert_form_entry(
    pairs: Sequence[tuple[str, str]],
    path: str,
    action: str,
    context: _Context,
) -> tuple[tuple[Phase2Step, ...], list[ConversionProblem]]:
    """A multi-field form step as one entry per field.

    All or nothing. A form filled in part is a different test: the submit that
    follows would exercise validation the case never described, and a runner
    cannot tell the difference. So every field needs its own target and its own
    value, and one that does not resolve leaves the whole step unconverted with
    that field named - which is the locator a human has to discover.
    """
    steps: list[Phase2Step] = []
    problems: list[ConversionProblem] = []

    for label, value in pairs:
        at = f"{path}.test_data[{label}]"
        locator, ambiguous = context.locators.named(label)
        if ambiguous:
            problems.append(
                context.problem(
                    ProblemKind.AMBIGUOUS_LOCATOR,
                    at,
                    f"the field {label!r} matches more than one recorded control "
                    "on this screen, so which one to use is a guess. Name the "
                    "control as the evidence recorded it.",
                )
            )
            continue
        resolved = context.target(locator)
        if resolved is None:
            problems.append(
                context.problem(
                    ProblemKind.MISSING_LOCATOR,
                    at,
                    f"the field {label!r} matches no control the approved flow or "
                    "the evidence recorded for this screen, so it has no target. "
                    "The step is reported whole rather than emitted without this "
                    "field, because a form filled in part is a different test.",
                )
            )
            continue
        if SENSITIVE_VALUE.search(value):
            problems.append(
                context.problem(
                    ProblemKind.SENSITIVE_TEST_DATA,
                    at,
                    f"the value for {label!r} reads as a real secret, so it is not "
                    "written into an exported artifact. Supply a fixture "
                    "reference instead.",
                )
            )
            continue
        steps.append(
            Phase2Step(
                action=action,
                selector=resolved.selector,
                value=value,
                source_refs=resolved.refs,
                modality=resolved.locator.modality,
            )
        )

    if problems:
        return (), problems
    return tuple(steps), []


# --- the expected result -------------------------------------------------------


def _convert_outcome(
    context: _Context,
) -> tuple[list[Phase2Expectation], list[ConversionProblem]]:
    """The case's expected result as assertions this runner performs.

    More than one may apply: a result that quotes a message *and* names a
    destination yields both, because dropping either would weaken the case's
    objective. Each candidate claim has to clear two gates - the profile can
    check it, and the evidence grounds its value - and a claim that clears
    neither is reported rather than replaced by something vaguer.
    """
    refs = tuple(segment.segment_id for segment in context.segments)
    found: list[Phase2Expectation] = []
    problems: list[ConversionProblem] = []

    # The canonical assertions first, where the case states them: each is one
    # checkable claim, which is what this layer wants, instead of one sentence
    # that may contain two. The prose outcome is still read - it is the only
    # statement an older case has, and a case with assertions may still name a
    # destination only in its outcome.
    for index, declared in enumerate(context.case.assertions):
        expressed = _express(read_outcome(declared.assertion), context, refs, found)
        if not expressed:
            problems.append(
                context.problem(
                    ProblemKind.UNSUPPORTED_CAPABILITY,
                    f"assertions[{index}]",
                    f"the assertion {declared.assertion!r} is to be verified by "
                    f"{declared.verification_method!r}, and the "
                    f"{context.runner.name!r} runner has no assertion that "
                    "expresses it. The canonical check is preserved; another "
                    "runner, or a human, may perform it.",
                )
            )

    # Every outcome the case states, not only the prose one. `expected_results`
    # always opens with `expected_result`, so an older case is read exactly as
    # it was, and a case that states two outcomes gets both checked.
    for outcome in context.case.expected_results:
        _express(read_outcome(outcome), context, refs, found)

    if found:
        return found, problems

    return [], [
        *problems,
        context.problem(
            ProblemKind.UNMAPPABLE_EXPECTED_RESULT,
            _OUTCOME_PATH,
            f"{context.case.expected_result!r} - and the "
            f"{len(context.case.expected_results)} outcome(s) this case states "
            "- name neither a quoted text, a title, a dialog nor a destination "
            "the evidence knows, so none of "
            f"the {context.runner.name!r} runner's assertions "
            f"({', '.join(sorted(context.runner.assertions))}) can express it. "
            "Reported rather than turned into an assertion the case does not "
            "make: quote the exact text the application renders, or name the "
            "destination, or keep the check manual. The steps are unaffected, "
            "and the case is exportable as exploratory.",
        ),
    ]


def _express(
    reading: OutcomeReading,
    context: _Context,
    refs: tuple[str, ...],
    into: list[Phase2Expectation],
) -> list[Phase2Expectation]:
    """Every assertion this runner can make from one reading, appended to `into`.

    Shared by the canonical assertions and the prose outcome so that both go
    through the same two gates - the profile can check the claim, and the
    evidence grounds its value - and neither can take a shortcut the other
    does not have. Returns what *this* reading produced, so a caller can tell
    an unexpressed assertion from an unexpressed outcome.
    """
    produced: list[Phase2Expectation] = []
    for claim, value, locator, value_refs in _claims_in(reading, context):
        support = context.runner.checks(claim)
        if support is None:
            continue
        target = context.target(locator)
        if support.needs_target and target is None:
            continue
        if support.needs_value and not value:
            continue
        expectation = Phase2Expectation(
            type=support.assertion,
            value=value if support.needs_value else "",
            selector=target.selector if target is not None else None,
            source_refs=refs,
            # **Both halves, and the weaker of them.** A `text_contains` is a
            # claim that a string is rendered; its warrant is the warrant for
            # the string, not for the element it is scoped to. An assertion
            # pointed at an observed control whose literal appears only in a
            # specification is document-specified, and reporting it as observed
            # is the misrepresentation this axis exists to prevent.
            modality=weakest(
                target.locator.modality if target is not None else None,
                context.value_modality(value, value_refs)
                if support.needs_value and value
                else None,
            ),
        )
        if expectation in into:
            # The same claim stated twice - once as an assertion and once in
            # the prose outcome - is one assertion to the runner.
            produced.append(expectation)
            continue
        into.append(expectation)
        produced.append(expectation)
    return produced


def _claims_in(
    reading: OutcomeReading, context: _Context
) -> list[tuple[Claim, str, Locator | None, tuple[str, ...]]]:
    """The claims an expected result makes, each with its grounded value.

    Reading says what the sentence is about; this is where the evidence
    decides whether the claim can be made at all. A visibility claim needs a
    control whose accessible name *is* the quoted literal - an exact match,
    because "'Invalid password' is not shown" is a claim about an error message
    and a substring match would turn it into a claim about the password box.

    The fourth element is the evidence behind the *value*, which only this
    function knows. `destination_in` matched a destination against a recorded
    screen's URL and named the segments that recorded it; a quoted literal came
    out of the case's own sentence and has none, which is a different answer
    and now a distinguishable one. Empty means "nothing here grounds the
    value", never "not kept".
    """
    claims: list[tuple[Claim, str, Locator | None, tuple[str, ...]]] = []

    if reading.quoted is not None:
        locator = context.locators.exactly(reading.quoted) if reading.about_visibility else None
        if locator is not None:
            claims.append((reading.visibility_claim(), reading.quoted, locator, ()))
        else:
            # No control of that name: the text claim, which is what the
            # sentence says either way. A weaker true claim beats a vacuous one.
            claims.append((reading.text_claim(), reading.quoted, None, ()))

    if reading.denies_dialog:
        claims.append((Claim.NO_DIALOG, "", None, ()))

    destination = context.evidence.destination_in(reading.text)
    if destination is not None and (reading.claims_location or reading.denies_navigation):
        claims.append((reading.location_claim(), destination[0], None, destination[1]))

    return claims


def _is_vacuous(expectation: Phase2Expectation, runner: RunnerProfile) -> bool:
    """Whether an assertion as emitted would check nothing.

    Belt and braces: the conversion refuses to emit these, and readiness asks
    anyway, so a future profile or claim mapping that lets one through makes a
    case exploratory instead of shipping a test that cannot fail.
    """
    for support in runner.claims.values():
        if support.assertion != expectation.type:
            continue
        if support.needs_value and not expectation.value:
            return True
        return bool(support.needs_target and not expectation.selector)
    # An assertion type the profile does not list at all.
    return True


# --- preconditions -------------------------------------------------------------


def _check_prerequisites(context: _Context) -> list[ConversionProblem]:
    """Preconditions the artifact cannot establish on its own.

    A runner starts from a cold browser at the case's URL, so a precondition is
    satisfied only when what it names is where the case already starts - decided
    against the evidence, not by reading the sentence for intent. Anything else
    is an environmental requirement: the case is preserved, the requirement is
    named, and the case is not exported as execution-ready, because a test that
    needs state nobody arranged fails for the wrong reason.
    """
    problems: list[ConversionProblem] = []
    url = context.url[0] if context.url is not None else ""

    for index, precondition in enumerate(context.case.preconditions):
        destination = context.evidence.destination_in(precondition)
        if destination is not None and destination[0].lower() in url.lower():
            continue
        problems.append(
            context.problem(
                ProblemKind.UNSATISFIED_PREREQUISITE,
                f"preconditions[{index}]",
                f"the precondition {precondition!r} is not something the runner "
                "can establish, and the conversion cannot show it already holds "
                f"where the case starts ({url or 'no resolved URL'}). Arrange it "
                "in the environment, or add the steps that establish it to the "
                "canonical case.",
            )
        )
    return problems
