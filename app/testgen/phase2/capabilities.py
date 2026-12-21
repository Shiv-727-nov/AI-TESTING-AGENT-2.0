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

from app.testgen.phase2.intent import Claim, Operation

__all__ = [
    "PLAYWRIGHT_RUNNER",
    "ClaimSupport",
    "LocatorSyntax",
    "OperationSupport",
    "RunnerProfile",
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
    claims={
        Claim.TEXT_PRESENT: ClaimSupport(assertion="text_contains"),
        Claim.TEXT_ABSENT: ClaimSupport(assertion="not_text_contains"),
        Claim.TITLE_CONTAINS: ClaimSupport(assertion="title_contains"),
        # Both visibility assertions default an absent selector to the whole
        # document, which would assert that the page exists.
        Claim.ELEMENT_VISIBLE: ClaimSupport(assertion="element_visible", needs_target=True),
        Claim.ELEMENT_HIDDEN: ClaimSupport(assertion="element_not_visible", needs_target=True),
        Claim.LOCATION_CONTAINS: ClaimSupport(assertion="url_contains"),
        Claim.LOCATION_EXCLUDES: ClaimSupport(assertion="url_not_contains"),
        # The one assertion whose value carries no information.
        Claim.NO_DIALOG: ClaimSupport(assertion="no_dialog", needs_value=False),
    },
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
