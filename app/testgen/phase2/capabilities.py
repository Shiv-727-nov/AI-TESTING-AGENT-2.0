"""What a target runner can express. The only module that knows a runner.

The second conversion layer, and the answer to "where do I change this when
the runner changes". A `RunnerProfile` is a declaration: which canonical
`Operation`s it performs and under what action name, which `Claim`s it checks
and under what assertion type, what each needs to be meaningful, how it spells
a locator, and whether it navigates on its own. Nothing else in the package
contains a runner's vocabulary, so:

* a runner that gains an operation is one entry in its profile;
* a runner that lacks one reports an explicit capability gap instead of having
  the gap papered over with a different operation;
* a second runner is a second profile, and the conversion code is unchanged;
* a drift test can compare a profile against the runner's own source, which
  `tests/test_testgen_phase2_capabilities.py` does.

`PLAYWRIGHT_RUNNER` is read from `app/execution/runner/playwright_runner.py` —
the copy vendored from the Phase 2 engine and kept byte-identical to it, which
is also the module an `EXECUTION_MODE=local` run imports. Every entry below is
a branch that file actually implements; the comments say which, because a
profile that drifts from the runner it names is worse than no profile.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from app.contracts.assertions import (
    ASSERTION_REGISTRY,
    LOCAL_ENGINE_NAME,
    SERVICE_ENGINE_NAME,
    executable_by,
)
from app.testgen.phase2.intent import Claim, Operation

__all__ = [
    "CLAIM_ASSERTIONS",
    "PLAYWRIGHT_RUNNER",
    "PLAYWRIGHT_SERVICE_RUNNER",
    "ClaimSupport",
    "LocatorSyntax",
    "OperationSupport",
    "RunnerProfile",
    "profile_for_engine",
]


@dataclass(frozen=True)
class LocatorSyntax:
    """How a runner spells the two kinds of target the evidence can supply.

    A capture records a control's ARIA role and accessible name and
    deliberately never a CSS path; a specification sometimes states a CSS
    selector outright. A profile says how to write the first and whether it
    accepts the second, so a runner that takes neither simply resolves no
    targets rather than being handed a string it cannot parse.
    """

    #: Template for a role and an accessible name, e.g. Playwright's
    #: `role=button[name="Save"]`.
    role_name_template: str = ""
    accepts_css: bool = False
    #: Characters that must be escaped inside a name, and their replacement.
    escape: Mapping[str, str] = field(default_factory=lambda: {'"': '\\"'})

    @property
    def supports_role_name(self) -> bool:
        return bool(self.role_name_template)

    def for_role_name(self, role: str, name: str) -> str | None:
        if not self.supports_role_name:
            return None
        for character, replacement in self.escape.items():
            name = name.replace(character, replacement)
        return self.role_name_template.format(role=role, name=name)


@dataclass(frozen=True)
class OperationSupport:
    """How one runner performs one canonical operation.

    `needs_target` and `needs_value` are what make the operation *mean*
    something rather than merely serialise: a fill with no value fills nothing,
    and a click with no target clicks whatever the runner's fallbacks find,
    which is a test that passes by accident.
    """

    action: str
    needs_target: bool = False
    needs_value: bool = False
    accepts_target: bool = True
    accepts_value: bool = True
    #: True when a value naming a duration is accepted in place of a target,
    #: as a wait takes either.
    value_or_target: bool = False


@dataclass(frozen=True)
class ClaimSupport:
    """How one runner checks one canonical claim.

    `needs_target` marks an assertion that is vacuous without one: a runner
    that defaults a missing selector to the whole document turns "the Save
    button is visible" into "the page exists".
    """

    assertion: str
    needs_target: bool = False
    needs_value: bool = True


@dataclass(frozen=True)
class RunnerProfile:
    """One target runner's capabilities, as data.

    Construct a new one to target a new runner; nothing else in the package
    needs to change. `contract_source` travels with the report so an operator
    can tell which revision an artifact was built for.
    """

    name: str
    contract_source: str
    locators: LocatorSyntax
    operations: Mapping[Operation, OperationSupport]
    claims: Mapping[Claim, ClaimSupport]
    #: Which execution engine this profile describes, in
    #: `app.contracts.assertions`' vocabulary. Carried so a reader of an
    #: artifact can tell *which* runner a capability gap belongs to - the two
    #: engines do not check the same set, and "unsupported" without an engine
    #: name sends an operator to the wrong place.
    engine: str = LOCAL_ENGINE_NAME
    #: Keys a case carries. Documented so a report can state the shape it
    #: emitted without a reader opening the runner.
    case_keys: tuple[str, ...] = ("id", "name", "url", "steps", "expected")
    #: True when the runner opens the case's URL before running its steps.
    #: False means the conversion has to emit an opening navigation itself,
    #: or every case would run against a blank page.
    navigates_implicitly: bool = False
    #: Notes about the runner that a reviewer of the artifact should see.
    caveats: tuple[str, ...] = ()

    def performs(self, operation: Operation) -> OperationSupport | None:
        """How this runner performs `operation`, or `None` if it cannot."""
        return self.operations.get(operation)

    def checks(self, claim: Claim) -> ClaimSupport | None:
        """How this runner checks `claim`, or `None` if it cannot."""
        return self.claims.get(claim)

    @property
    def actions(self) -> frozenset[str]:
        return frozenset(support.action for support in self.operations.values())

    @property
    def assertions(self) -> frozenset[str]:
        return frozenset(support.assertion for support in self.claims.values())

    def describe(self) -> dict[str, Any]:
        """The profile as reportable data, for the diagnostics response."""
        return {
            "runner": self.name,
            "engine": self.engine,
            "contract_source": self.contract_source,
            "navigates_implicitly": self.navigates_implicitly,
            "operations": {
                operation.value: support.action
                for operation, support in sorted(self.operations.items())
            },
            "unsupported_operations": sorted(
                operation.value for operation in Operation if operation not in self.operations
            ),
            "claims": {
                claim.value: support.assertion for claim, support in sorted(self.claims.items())
            },
            "unsupported_claims": sorted(
                claim.value for claim in Claim if claim not in self.claims
            ),
            "caveats": list(self.caveats),
        }


#: Canonical claim -> the assertion type that checks it.
#:
#: **One mapping, and it is not per engine.** What a claim *means* does not
#: change with the runner; only whether a runner can check it does. So this
#: says which assertion expresses each claim, and `_claims_for` filters by what
#: an engine actually evaluates. A claim whose type an engine lacks is absent
#: from that engine's profile, which is what turns a capability gap into a
#: reported problem instead of a substitution.
CLAIM_ASSERTIONS: Mapping[Claim, str] = {
    Claim.TEXT_PRESENT: "text_contains",
    Claim.TEXT_ABSENT: "not_text_contains",
    Claim.TEXT_EQUALS: "text_equals",
    Claim.TITLE_CONTAINS: "title_contains",
    Claim.TITLE_EQUALS: "title_equals",
    Claim.ELEMENT_VISIBLE: "element_visible",
    Claim.ELEMENT_HIDDEN: "element_not_visible",
    Claim.ELEMENT_ATTACHED: "element_attached",
    Claim.ELEMENT_DETACHED: "element_detached",
    Claim.ELEMENT_CHECKED: "element_checked",
    Claim.ELEMENT_UNCHECKED: "element_unchecked",
    Claim.ELEMENT_ENABLED: "element_enabled",
    Claim.ELEMENT_DISABLED: "element_disabled",
    Claim.ELEMENT_FOCUSED: "element_focused",
    Claim.ELEMENT_COUNT: "element_count",
    Claim.INPUT_VALUE: "input_value",
    Claim.SELECTED_OPTION: "selected_option",
    Claim.LOCATION_CONTAINS: "url_contains",
    Claim.LOCATION_EXCLUDES: "url_not_contains",
    Claim.LOCATION_EQUALS: "url_equals",
    Claim.NO_DIALOG: "no_dialog",
}


def _claims_for(engine: str) -> Mapping[Claim, ClaimSupport]:
    """Every claim `engine` can check, with the registry's own requirements.

    `needs_target` and `needs_value` are read from the assertion's entry rather
    than restated: a profile that said an assertion needed no selector when the
    registry said it did would emit an assertion about the whole document in
    place of one about an element, and that is exactly the class of defect the
    single declaration exists to close.
    """
    runnable = executable_by(engine)
    return {
        claim: ClaimSupport(
            assertion=name,
            needs_target=ASSERTION_REGISTRY[name].needs_selector,
            needs_value=ASSERTION_REGISTRY[name].needs_value,
        )
        for claim, name in CLAIM_ASSERTIONS.items()
        if name in runnable
    }


#: The Phase 2 execution runner, as its source defines it.
#:
#: Read from `run_test_case`: it dispatches each step on a lowercased `action`
#: against its own synonym tuples, takes a step's target from `selector` (or
#: `target`) and its value from `value` (or `text`), and evaluates root-level
#: `expected` entries by `type` after the steps. The action names chosen below
#: are the first synonym in each of its tuples; the assertion names are its own
#: `exp_type` comparisons. `SUPPORTED_ACTIONS` and `SUPPORTED_EXPECTATIONS`
#: declare both vocabularies, and
#: `tests/test_testgen_phase2_capabilities.py` compares this profile against
#: them so a rename on either side fails by name.
#:
#: `contract_source` names the vendored copy in this repository, which is the
#: module `EXECUTION_MODE=local` imports and `app.execution.mapping` reads —
#: and which `tests/test_execution_integration.py` keeps byte-identical to its
#: Phase 2 source. It deliberately does not name a remote branch: this string
#: is reported to operators through `runner_capabilities()`, and a revision on
#: an unmerged branch is one they may not have, may not be able to read, and
#: which can be rewritten without this backend changing.
PLAYWRIGHT_RUNNER = RunnerProfile(
    name="playwright",
    contract_source="app/execution/runner/playwright_runner.py",
    locators=LocatorSyntax(
        # What `page.locator()` takes, which is where every target is used.
        role_name_template='role={role}[name="{name}"]',
        accepts_css=True,
    ),
    # `url` is read only as a fallback *inside* the navigate branch, so the
    # runner never opens a page of its own accord.
    navigates_implicitly=False,
    operations={
        Operation.NAVIGATE: OperationSupport(action="goto", needs_value=True, accepts_target=False),
        Operation.ENTER_TEXT: OperationSupport(action="fill", needs_target=True, needs_value=True),
        Operation.CLICK: OperationSupport(action="click", needs_target=True, accepts_value=False),
        Operation.CHOOSE_OPTION: OperationSupport(
            action="select", needs_target=True, needs_value=True
        ),
        Operation.PRESS_KEY: OperationSupport(
            action="press", needs_value=True, accepts_target=False
        ),
        Operation.HOVER: OperationSupport(action="hover", needs_target=True, accepts_value=False),
        # The runner scrolls the window, so a target would be noise.
        Operation.SCROLL: OperationSupport(
            action="scroll", accepts_target=False, accepts_value=False
        ),
        Operation.WAIT: OperationSupport(action="wait", value_or_target=True),
        # An inspection is this runner's `assert` step, and that step takes
        # *either* a text to find or an element to look at: given a selector and
        # no value it resolves the element uniquely and checks that it is
        # visible, failing as `assertion_failed`. So a quoted literal is not the
        # only way to express one - a resolved target is the other, which is
        # what `value_or_target` says. Declaring `needs_value` here reported
        # every un-quoted inspection as unmappable even where the case named
        # the element to look at, which is 87 cases across the stored suites.
        Operation.INSPECT: OperationSupport(action="assert", value_or_target=True),
    },
    engine=LOCAL_ENGINE_NAME,
    # Read from the registry for this engine. It used to be written out here,
    # and `element_not_visible`'s `needs_target` was the only thing stopping an
    # absent selector from asserting that the page exists - a fact stated in
    # two places that could disagree.
    claims=_claims_for(LOCAL_ENGINE_NAME),
    caveats=(
        (
            "The runner dismisses every dialog it sees, so a case whose outcome "
            "is a browser alert cannot be verified positively - only "
            "`no_dialog`, its negative, exists."
        ),
        (
            "On a *failing* element_visible assertion the runner falls back to "
            "document.querySelector with the same string, which cannot parse "
            "Playwright role= syntax. The assertion still fails, but the "
            "reported error is about the selector rather than the element."
        ),
        (
            "The runner's own fallbacks (get_by_placeholder, an input[type=...] "
            "guess, a submit-button guess, pressing Enter) are not relied on: a "
            "step is emitted with the target the evidence supports or not at all."
        ),
    ),
)


#: The Phase 2 **service** engine, which is the production path.
#:
#: Not a different runner so much as a larger one: `app.execution.parity`
#: records that local is a strict subset, and the registry says exactly which
#: assertions the subset leaves out. Declaring the service profile is what lets
#: a deployment running the service express a checked checkbox, a field's
#: value or an element count - claims the vendored copy cannot evaluate and
#: which were therefore, until the registry existed, expressed as whichever
#: weaker assertion happened to be nearby.
#:
#: The operations are the same set: both engines dispatch the same action
#: names, and the service's extra UI actions (`focus`, `wait_for`) have no
#: canonical `Operation` to express them, so claiming them here would be a
#: profile ahead of the vocabulary.
PLAYWRIGHT_SERVICE_RUNNER = RunnerProfile(
    name="playwright-service",
    contract_source="backend-execution/utils/playwright_runner.py",
    locators=PLAYWRIGHT_RUNNER.locators,
    navigates_implicitly=PLAYWRIGHT_RUNNER.navigates_implicitly,
    operations=PLAYWRIGHT_RUNNER.operations,
    engine=SERVICE_ENGINE_NAME,
    claims=_claims_for(SERVICE_ENGINE_NAME),
    caveats=(
        (
            "The service resolves a target from several signals, so a case that "
            "runs here may resolve an element the vendored local runner would "
            "not. Nothing is emitted that relies on it: the conversion writes "
            "the one selector the evidence supports."
        ),
    ),
)

#: Engine name -> profile. The one place a mode becomes a vocabulary.
_PROFILES: Mapping[str, RunnerProfile] = {
    LOCAL_ENGINE_NAME: PLAYWRIGHT_RUNNER,
    SERVICE_ENGINE_NAME: PLAYWRIGHT_SERVICE_RUNNER,
}


def profile_for_engine(engine: str | None) -> RunnerProfile:
    """The profile for `engine`, defaulting to the narrower one.

    **The default is deliberately the subset.** A case converted against the
    service profile and then run locally would meet an assertion the local
    engine answers `unsupported_assertion` to; converted against the local
    profile and run on the service, every assertion it carries is evaluated.
    So an unknown or unset engine gets the vocabulary that runs anywhere.
    """
    return _PROFILES.get((engine or "").strip().lower(), PLAYWRIGHT_RUNNER)
