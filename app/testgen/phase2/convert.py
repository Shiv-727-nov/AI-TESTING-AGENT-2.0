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
from dataclasses import dataclass, field
from typing import Any

from app.contracts.authentication import AuthenticationPolicy, AuthProfile, SessionRequirement
from app.evidence.modality import EvidenceModality, modality_of, weakest
from app.schemas.flow import Flow, Screen
from app.schemas.source import SourceSegment
from app.schemas.testing import QATestCase, QATestStep, TestSuite
from app.testgen.phase2.artifact import Phase2Case, Phase2Expectation, Phase2Step
from app.testgen.phase2.authentication import classify_authentication, step_evidence
from app.testgen.phase2.capabilities import PLAYWRIGHT_RUNNER, RunnerProfile
from app.testgen.phase2.evidence import (
    EvidenceIndex,
    Locator,
    LocatorIndex,
    Target,
    match_key,
)
from app.testgen.phase2.gate import assess_gate
from app.testgen.phase2.intent import (
    Claim,
    Operation,
    OutcomeReading,
    VerificationMethod,
    operation_suits_role,
    quoted_literal,
    read_field_pairs,
    read_operation_in_context,
    read_outcome,
    read_verification_method,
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
    #: The locator index the case's *expectations* resolve against: the
    #: destination screen's where its steps navigate, `None` (meaning
    #: `locators`) where they do not. Set after the steps are converted,
    #: because which boundaries a case crosses is a property of what its steps
    #: resolved to.
    outcome_locators: LocatorIndex | None = None
    #: Where the case ends up, named, so the context is reportable.
    outcome_screen_id: str = ""
    #: The screen the *current* step is performed on. Starts as the case's own
    #: and moves with each navigation boundary crossed, which is the same walk
    #: that decides which index the step resolves against.
    step_screen_id: str = ""
    #: Controls this case's **steps** resolved to, in order, as the step
    #: converter resolved them.
    #:
    #: **Steps, not expectations.** What a case *does* is what tells a sign-in
    #: it performs from one it presupposes; an assertion that a "Sign out" link
    #: is visible is not a case that signs out. So this is appended only where
    #: a step's target resolves, and `app.testgen.phase2.authentication` reads
    #: nothing else about the case's behaviour.
    acted_on: list[tuple[Locator, bool]] = field(default_factory=list)

    def acts_on(self, locator: Locator, *, typed: bool) -> None:
        """Record that a step acted on this control, and whether it typed."""
        self.acted_on.append((locator, typed))

    def now_on_screen(self, screen_id: str) -> None:
        """Name the screen the next steps are performed on."""
        object.__setattr__(self, "step_screen_id", screen_id)

    def now_on(self, locators: LocatorIndex) -> None:
        """Move the index the *steps* resolve against to the current screen.

        Called as a step crosses a navigation boundary, so the step after it
        resolves on the screen it is actually performed on. Written through
        `object.__setattr__` for the reason `arrives_at` documents.
        """
        object.__setattr__(self, "locators", locators)

    def arrives_at(self, screen_id: str, locators: LocatorIndex | None) -> None:
        """Record the screen the case's steps leave the browser on.

        **Written through `object.__setattr__` on purpose.** The context is
        frozen so that nothing can quietly rebind the evidence a case is being
        judged against; the destination is not an exception to that, it is a
        *result* of the same case's steps and is known only once they have
        resolved. Two named assignments, once per case, in the one function
        that owns the conversion - rather than an unfrozen dataclass whose
        every field becomes rebindable to make room for them.
        """
        object.__setattr__(self, "outcome_screen_id", screen_id)
        if locators is not None:
            object.__setattr__(self, "outcome_locators", locators)

    @property
    def claim_locators(self) -> LocatorIndex:
        """The index an *outcome* resolves against.

        The destination screen's where the case navigates, the starting
        screen's where it does not. Steps keep using `locators`: a step acts on
        the screen it is performed on, which is the whole distinction.
        """
        return self.outcome_locators or self.locators

    def observed_steps(self) -> Any:
        """What the steps did, in the shape the authentication layer reads."""
        return step_evidence(
            typed_input_types=[
                locator.input_type
                for locator, typed in self.acted_on
                if typed and locator.input_type
            ],
            acted_on=[(locator.role, locator.name) for locator, _ in self.acted_on],
            submitted=any(not typed for _, typed in self.acted_on),
        )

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
    available_profiles: frozenset[str] = frozenset(),
    require_profile: str | None = None,
    policy: AuthenticationPolicy | None = None,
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

    `available_profiles` names the sign-ins for which a session has actually
    been *established* on this host. `policy` is the project's own
    authentication declaration - which profiles exist, what they protect, and
    whether every case runs signed in - and is the only thing that can say a
    case needs a session it does not obtain for itself. Passing no policy means
    this project declares no authentication, so no case needs one.

    `require_profile` is the older, narrower form of the same statement and is
    kept so existing callers behave exactly as they did: it is read as a policy
    declaring that one profile and requiring it of every case.
    """
    policy = _policy_for(policy, require_profile)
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
                available_profiles=available_profiles,
                policy=policy,
            )
            for case in suite.qa
        ),
        runner=runner,
    )


def _navigation_boundaries(flow: Flow, screen: Screen | None) -> dict[str, str]:
    """`control name key -> destination screen id`, for edges leaving `screen`.

    Read from the approved flow, which is where "clicking this goes there" is
    stated: an edge names the action that causes it, the action names the
    element it acts on, and the element has the label a case's target is
    matched against. Nothing is inferred from a URL or from the case's prose.

    An edge whose action names no element - a form submission, which acts on
    the form rather than on a control - contributes nothing, because there is
    no target for a step to match. Such a case keeps its starting screen, which
    is the conservative answer and never the wrong screen's controls.
    """
    if screen is None:
        return {}
    actions = {action.action_id: action for action in screen.actions}
    labels = {element.element_id: element.label for element in screen.elements}
    boundaries: dict[str, str] = {}
    for edge in flow.navigation:
        if edge.from_screen_id != screen.screen_id or edge.action_id is None:
            continue
        action = actions.get(edge.action_id)
        if action is None or action.element_id is None:
            continue
        label = labels.get(action.element_id)
        if not label:
            continue
        boundaries[match_key(label)] = edge.to_screen_id
    return boundaries


def _destination_screen(
    flow: Flow, screen: Screen | None, acted_on: Sequence[tuple[Locator, bool]]
) -> Screen | None:
    """Where the case ends up, following one boundary per act that crosses one.

    A typing step never navigates, so it is skipped; a click or a submit may.
    Following the chain rather than taking the first boundary is what makes a
    case that navigates twice resolve against the screen it actually finishes
    on.
    """
    screens = {other.screen_id: other for other in flow.screens}
    here = screen
    boundaries = _navigation_boundaries(flow, here)
    for locator, typed in acted_on:
        if typed:
            continue
        destination = boundaries.get(locator.key)
        if destination is None or destination == (here.screen_id if here else ""):
            continue
        here = screens.get(destination)
        boundaries = _navigation_boundaries(flow, here)
    return here


def _policy_for(
    policy: AuthenticationPolicy | None, require_profile: str | None
) -> AuthenticationPolicy:
    """The policy to judge by, honouring the older `require_profile` flag.

    A caller that passed `require_profile="google"` meant "every case of this
    project runs signed in as google", and that is exactly a one-profile policy
    with `require_all_cases`. Expressing it that way rather than keeping a
    second code path is what stops the two from drifting - and the provider is
    now whatever the caller named, never a literal compiled in here.
    """
    if policy is not None:
        return policy
    if not require_profile:
        return AuthenticationPolicy()
    return AuthenticationPolicy(
        profiles={
            require_profile: AuthProfile(
                name=require_profile,
                provider=require_profile,
                session=SessionRequirement.ESTABLISHED,
                detail="declared by the caller's require_profile",
            )
        },
        default_profile=require_profile,
        require_all_cases=True,
    )


def _convert_case(
    case: QATestCase,
    screen: Screen | None,
    flow: Flow,
    evidence: EvidenceIndex,
    runner: RunnerProfile,
    fallback_target: FallbackTarget | None = None,
    *,
    available_profiles: frozenset[str] = frozenset(),
    policy: AuthenticationPolicy | None = None,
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
    # Where the case is as each step runs. It starts on its own screen and
    # moves whenever a step performs an act the flow says causes a navigation,
    # so step N+1 resolves against the screen step N left the browser on.
    here = screen
    boundaries = _navigation_boundaries(flow, here)
    screens_by_id = {other.screen_id: other for other in flow.screens}
    context.now_on_screen(screen.screen_id if screen is not None else "")
    for index, step in enumerate(case.steps):
        before = len(context.acted_on)
        converted, step_problems = _convert_step(step, index, context)
        problems.extend(step_problems)
        steps.extend(converted)
        for locator, typed in context.acted_on[before:]:
            if typed:
                continue
            destination = boundaries.get(locator.key)
            if destination is None or destination == (here.screen_id if here else ""):
                continue
            here = screens_by_id.get(destination)
            boundaries = _navigation_boundaries(flow, here)
            if here is not None:
                context.now_on(LocatorIndex.build(here, flow, evidence))
                context.now_on_screen(here.screen_id)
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

    # **Before the outcome is converted, because the outcome is about the
    # destination.** The runner evaluates a case's `expected` entries after all
    # its steps have run, so they describe wherever the steps left the browser.
    # Resolving them against the screen the case *started* on is how a case
    # came to assert that a link it had just clicked away from was still
    # visible - an assertion that fails against an application behaving
    # perfectly.
    if here is not None:
        # The steps have already walked the boundaries, so `here` *is* the
        # destination. The outcome resolves against it, because the runner
        # evaluates a case's `expected` entries after every step has run.
        moved = screen is None or here.screen_id != screen.screen_id
        context.arrives_at(
            here.screen_id,
            LocatorIndex.build(here, flow, evidence) if moved else None,
        )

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
                    # The opening navigation lands the browser on the screen
                    # the case starts on, whatever its later steps do.
                    screen_id=screen.screen_id if screen is not None else "",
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

    # **After the steps, because the steps are the evidence.** A case that
    # enters credentials into recorded password and identifier controls is
    # performing a sign-in, and could not be recognised as one before its
    # targets had resolved.
    decision = classify_authentication(
        case,
        policy=(policy or AuthenticationPolicy()),
        url=context.url[0] if context.url is not None else "",
        steps=context.observed_steps(),
        established_profiles=available_profiles,
    )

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
        gate=assess_gate(assessment, problems, auth=decision.requirement),
        authentication=decision,
    )


def _failed(problems: Sequence[ConversionProblem], index: int) -> bool:
    """Whether any blocking problem belongs to the canonical step at `index`."""
    prefix = f"steps[{index}]"
    return any(
        problem.blocks_execution
        and (problem.path == prefix or problem.path.startswith(f"{prefix}."))
        for problem in problems
    )


#: Claims the *service* engine checks and the vendored local one does not, with
#: what an operator can do about it. Read from the registry rather than listed,
#: so a claim that becomes executable stops producing this advice.
_ENGINE_ADVICE: dict[Claim, str] = {}


def _build_engine_advice() -> None:
    """Fill `_ENGINE_ADVICE` from the registry, once, at import."""
    from app.contracts.assertions import SERVICE_ENGINE_NAME, executable_by
    from app.testgen.phase2.capabilities import CLAIM_ASSERTIONS

    runnable = executable_by(SERVICE_ENGINE_NAME)
    for claim, assertion in CLAIM_ASSERTIONS.items():
        if assertion in runnable:
            _ENGINE_ADVICE[claim] = (
                f"The Phase 2 service engine evaluates {assertion!r}, so running "
                "this project in `http` execution mode would check it."
            )


_build_engine_advice()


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
    resolved: Target | None = None
    refs: tuple[str, ...] = value_refs
    # The step's warrant is its *target's*, and a step with no target has none
    # of its own - `goto` is the exception and sets it from the URL.
    modality = EvidenceModality.INFERRED
    strategy = ""
    if support.accepts_target:
        resolved = context.target(locator)
        if resolved is not None:
            selector = resolved.selector
            refs = refs or resolved.refs
            modality = resolved.locator.modality
            # Which ground the selector was written from, carried so a reviewer
            # can tell a role-and-name target from an id one without re-deriving
            # it. Reported beside the artifact, never inside it.
            strategy = resolved.locator.strategy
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

    if resolved is not None and support.accepts_target:
        # What this step acts on, for the authentication classification. The
        # control is already resolved here and nowhere else knows it.
        context.acts_on(resolved.locator, typed=support.needs_value and bool(value))
    return (
        Phase2Step(
            action=support.action,
            selector=selector if support.accepts_target else None,
            value=value if support.accepts_value else None,
            source_refs=refs,
            modality=modality,
            strategy=strategy,
            screen_id=context.step_screen_id,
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
        # **This screen's controls, and no other screen's.** A step is performed
        # on a screen; a control the case cannot reach answering to its target
        # is a step acting on the wrong element, and the miss is reported with
        # the screen that does declare the name.
        return context.locators.declared(step.target, scoped_only=True)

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
        context.acts_on(resolved.locator, typed=True)
        steps.append(
            Phase2Step(
                action=action,
                selector=resolved.selector,
                value=value,
                source_refs=resolved.refs,
                modality=resolved.locator.modality,
                strategy=resolved.locator.strategy,
                screen_id=context.step_screen_id,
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
    #: Claims this case made that the target engine has no assertion for.
    #: Collected across every reading and reported once each, because the same
    #: gap stated twice is one gap.
    unsupported: list[Claim] = []

    # The canonical assertions first, where the case states them: each is one
    # checkable claim, which is what this layer wants, instead of one sentence
    # that may contain two. The prose outcome is still read - it is the only
    # statement an older case has, and a case with assertions may still name a
    # destination only in its outcome.
    for index, declared in enumerate(context.case.assertions):
        expressed = _express(
            read_outcome(declared.assertion, declared=declared.verification_method),
            context,
            refs,
            found,
            unsupported,
        )
        if not expressed:
            if read_verification_method(declared.verification_method) is (
                VerificationMethod.MANUAL
            ):
                # The author said a person performs this check. Deriving an
                # automated assertion would report a check nobody asked for as
                # performed; reporting a capability gap would blame the runner
                # for declining to automate what was never meant to be.
                continue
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
        _express(read_outcome(outcome), context, refs, found, unsupported)

    # **Every claim the engine cannot check, named with the engine.** Reported
    # whether or not something else was expressed: a case whose state claim
    # went unchecked has not verified what it says it verifies, and the gate
    # must see that rather than a `READY` earned by its other assertion.
    for claim in unsupported:
        problems.append(
            context.problem(
                ProblemKind.UNSUPPORTED_CAPABILITY,
                _OUTCOME_PATH,
                f"this case claims {claim.value!r}, and the "
                f"{context.runner.engine!r} execution engine evaluates no "
                "assertion that expresses it. Nothing weaker is emitted in its "
                "place: an assertion that holds whether or not the claim is "
                "true would report a check nobody made. "
                f"{_ENGINE_ADVICE.get(claim, '')}".strip(),
            )
        )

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
    unsupported: list[Claim] | None = None,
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
            # **The engine cannot check this, and that is a finding.** Dropping
            # it silently is how "the checkbox is checked" became an assertion
            # that the checkbox is visible: the claim was read correctly and
            # then disappeared. The caller turns this into a reported gap.
            if unsupported is not None and claim not in unsupported:
                unsupported.append(claim)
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
            strategy=target.locator.strategy if target is not None else "",
            source_refs=refs,
            screen_id=context.outcome_screen_id,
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

    if reading.human_only:
        # Declared a human check. Nothing is derived - see `VerificationMethod`.
        return claims

    if reading.quoted is not None:
        locator = context.claim_locators.exactly(reading.quoted) if reading.about_state else None
        if locator is not None:
            claims.append((reading.visibility_claim(), reading.quoted, locator, ()))
        else:
            # No control of that name: the text claim, which is what the
            # sentence says either way. A weaker true claim beats a vacuous one.
            claims.append((reading.text_claim(), reading.quoted, None, ()))
    else:
        # **No quotation marks, but the assertion said what it checks.** The
        # literal is taken from the *recording*, never from the sentence, so
        # what gets asserted is a string a browser was observed to render. A
        # sentence that names nothing recorded still produces no claim.
        grounded = (
            context.evidence.observed_phrase_in(reading.text)
            if (reading.about_text or reading.about_state or reading.claims_title)
            else None
        )
        if grounded is not None:
            literal, value_refs = grounded
            locator = context.claim_locators.exactly(literal) if reading.about_state else None
            if locator is not None:
                claims.append((reading.visibility_claim(), literal, locator, value_refs))
            else:
                claims.append((reading.text_claim(), literal, None, value_refs))
        elif reading.about_state:
            # **A project with no capture still declares its elements.** Nothing
            # was *recorded*, so `observed_phrase_in` finds nothing - but the
            # approved flow names this screen's controls, a reviewer signed
            # them off, and a claim that one of them is visible is a claim
            # about something the source establishes. The locator carries its
            # own weaker warrant (`document_specified`), so the assertion is
            # emitted qualified rather than as an observation: see
            # `Phase2Expectation.modality`. Without this a document-sourced
            # project could state no element-state outcome at all, and the
            # contract would differ by evidence kind.
            declared, ambiguous = context.claim_locators.in_prose(reading.text)
            # The same floor `observed_phrase_in` keeps, and for the same
            # reason: a control named "On" or "Go" appears inside ordinary
            # sentences, and grounding a visibility claim on that coincidence
            # asserts something nobody meant.
            if declared is not None and not ambiguous and len(declared.name.strip()) >= 3:
                claims.append((reading.visibility_claim(), declared.name, declared, declared.refs))

    if reading.denies_dialog:
        claims.append((Claim.NO_DIALOG, "", None, ()))

    destination = context.evidence.destination_in(reading.text)
    if destination is not None and (reading.about_location or reading.denies_navigation):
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
