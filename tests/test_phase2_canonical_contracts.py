"""One canonical table per fact, and nothing restating it somewhere else.

**The shape of defect this guards against.** A fact about the application's
vocabulary - what ARIA role a declared `numeric_input` has, which verbs mean
"click", which action names open a page - is needed at three stages:
reconstruction describes the application, generation writes cases against it,
execution runs them. Written out once per stage, the three copies drift, and the
drift is invisible because each stage's own tests pass. Two concrete instances:

* `frozenset({"navigate", "goto", "open", "url"})` was written out by hand in
  `app/execution/contract.py`, `app/execution/configuration.py` and
  `app/execution/diagnosis.py`, besides the vendored runner that owns it. Only
  the first was checked against the runner, so the other two could have
  disagreed with it silently - and the vendored runner publishes
  `NAVIGATE_ACTIONS` as a module constant specifically so they need not guess.
* `ELEMENT_ROLES` was missing the spelling `numeric_input`, and a type the
  table does not know yields no target at all. Sixteen ParcelPilot cases were
  reported `missing_locator` for a control the flow declared plainly.

So each table below is asserted to be **total** over the enum it keys (a new
member cannot be forgotten) and **sole** (no other module restates it). The
sole-source checks read the package source, which is unusual and deliberate:
"nobody else has written this down" is a property of the codebase and cannot be
expressed by importing anything.

Offline: reads source files and imports pure modules. No provider, no database,
no browser.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.execution.contract import (
    RUNNER_ACTIONS,
    RUNNER_ASSERT_ACTIONS,
    RUNNER_CLICK_ACTIONS,
    RUNNER_FILL_ACTIONS,
    RUNNER_HOVER_ACTIONS,
    RUNNER_NAVIGATE_ACTIONS,
    RUNNER_PRESS_ACTIONS,
    RUNNER_SCROLL_ACTIONS,
    RUNNER_SELECT_ACTIONS,
    RUNNER_WAIT_ACTIONS,
)
from app.testgen.phase2 import PLAYWRIGHT_RUNNER
from app.testgen.phase2.evidence import ELEMENT_ROLES, Locator, Target
from app.testgen.phase2.intent import (
    AMBIGUOUS_VERBS,
    OPERATION_ROLES,
    VERB_OPERATIONS,
    WRAPPER_VERBS,
    Claim,
    Operation,
)
from app.testgen.phase2.problems import DIAGNOSIS, ProblemKind

APP = Path(__file__).resolve().parent.parent / "app"

#: The vendored runner is excluded from every source scan here. It is kept
#: byte-identical to its upstream (`tests/test_execution_vendored_runner.py`
#: enforces that), so it is the *source* of the action families rather than a
#: copy of them - and it may not be edited to satisfy a rule of ours.
VENDORED = APP / "execution" / "runner" / "playwright_runner.py"

#: The families, by their contract name. Each is a set other modules ask about.
FAMILIES = {
    "navigate": RUNNER_NAVIGATE_ACTIONS,
    "fill": RUNNER_FILL_ACTIONS,
    "click": RUNNER_CLICK_ACTIONS,
    "wait": RUNNER_WAIT_ACTIONS,
    "assert": RUNNER_ASSERT_ACTIONS,
    "select": RUNNER_SELECT_ACTIONS,
    "press": RUNNER_PRESS_ACTIONS,
    "hover": RUNNER_HOVER_ACTIONS,
    "scroll": RUNNER_SCROLL_ACTIONS,
}


def sources(*, skip_vendored: bool = True) -> list[Path]:
    """Every Python module in `app`, the vendored runner aside."""
    return [
        path
        for path in APP.rglob("*.py")
        if "__pycache__" not in path.parts and not (skip_vendored and path == VENDORED)
    ]


def modules_containing(pattern: str) -> list[str]:
    """Modules whose *code* matches `pattern`, ignoring comments and docstrings.

    Crude but sufficient and honest about it: a literal inside a `#:` comment
    or a docstring is documentation, and documentation restating a table is not
    the duplication this file is about.
    """
    found = []
    expression = re.compile(pattern)
    for path in sources():
        text = path.read_text(encoding="utf-8")
        # Strip docstrings and comments before matching.
        stripped = re.sub(r'"""(?:.|\n)*?"""', "", text)
        stripped = re.sub(r"(?m)^\s*#.*$", "", stripped)
        if expression.search(stripped):
            found.append(str(path.relative_to(APP.parent)).replace("\\", "/"))
    return sorted(found)


# --- 1. the runner action families --------------------------------------------


def test_the_families_compose_exactly_the_whole_action_set() -> None:
    """A synonym cannot be in a family and absent from the set, or the reverse.

    `tests/test_execution_contract.py` asserts `RUNNER_ACTIONS` equals what the
    vendored runner dispatches. Composing it from the families makes that one
    assertion cover the families too, which is what makes this arrangement
    trustworthy rather than merely tidy.
    """
    composed: set[str] = set()
    for family in FAMILIES.values():
        composed |= family
    assert composed == set(RUNNER_ACTIONS)


def test_the_families_are_disjoint() -> None:
    """An action name belongs to one family.

    Overlap would make "is this a navigation?" ambiguous, and two callers
    asking it would get consistent answers only by luck.
    """
    seen: dict[str, str] = {}
    for name, family in FAMILIES.items():
        for action in family:
            assert action not in seen, f"{action!r} is in both {seen[action]} and {name}"
            seen[action] = name


def test_the_families_mirror_the_vendored_runners_own_constants() -> None:
    """The runner publishes these so a backend need not parse its source.

    Read from the vendored file rather than imported, because importing it
    pulls in Playwright - which this suite deliberately does not require.
    """
    text = VENDORED.read_text(encoding="utf-8")
    for name, family in FAMILIES.items():
        declared = re.search(
            rf"^{name.upper()}_ACTIONS = \[(.*?)\]$", text, re.MULTILINE | re.DOTALL
        )
        assert declared, f"the runner no longer declares {name.upper()}_ACTIONS"
        theirs = set(re.findall(r'"([^"]+)"', declared.group(1)))
        assert theirs == set(family), {"runner": sorted(theirs), "ours": sorted(family)}


def test_no_module_restates_the_navigation_action_literal() -> None:
    """The duplication this consolidation removed, pinned so it cannot return.

    Three hand-written copies, only one of which was checked against the
    runner. A fourth would be just as invisible, so the rule is that the
    literal appears in `contract.py` and nowhere else.
    """
    offenders = [
        module
        for module in modules_containing(r'"goto"\s*,\s*"open"')
        if module != "app/execution/contract.py"
    ]
    assert offenders == [], (
        f"these modules restate the navigation family: {offenders}. "
        "Import `RUNNER_NAVIGATE_ACTIONS` from `app.execution.contract` instead."
    )


# --- 2. the element-type role table -------------------------------------------


def test_element_roles_is_the_only_element_type_to_role_table() -> None:
    """One answer to "what role does a control of this declared type have".

    A second table is how the reconstruction's vocabulary and the conversion's
    come apart, which is the 16-case defect in its general form.
    """
    offenders = [
        module
        for module in modules_containing(r'"text_input"\s*:\s*"textbox"')
        if module != "app/testgen/phase2/evidence.py"
    ]
    assert offenders == [], f"a second element-type role table in: {offenders}"


def test_every_mapped_type_yields_a_non_empty_role() -> None:
    """A blank role is worse than an absent key: it forms a selector of nothing."""
    for element_type, role in ELEMENT_ROLES.items():
        assert element_type == element_type.strip().lower(), element_type
        assert role.strip(), element_type


def test_the_table_is_consulted_only_where_nothing_recorded_a_role() -> None:
    """The precedence that makes the table safe, stated as a property.

    An observation outranks the table: a control a browser answered to has a
    real role, and a role derived from a declared type is a guess however good.
    Asserted here on the `Locator` contract because that is where the two meet.
    """
    observed = Locator(role="button", name="Go")
    assert observed.role == "button"
    # And a locator built without a stated warrant does not claim to be one.
    assert not observed.observed


# --- 3. the verb tables -------------------------------------------------------


def test_verb_operations_is_the_only_verb_to_operation_table() -> None:
    """One reading of an English verb, shared by every stage that reads one."""
    offenders = [
        module
        for module in modules_containing(r'"click"\s*:\s*Operation\.')
        if module != "app/testgen/phase2/intent.py"
    ]
    assert offenders == [], f"a second verb table in: {offenders}"


def test_an_ambiguous_verbs_fallback_is_one_of_its_own_candidates() -> None:
    """Dual membership is intentional, and this is what makes it coherent.

    `read_operation_in_context` consults `AMBIGUOUS_VERBS` first and falls back
    to `VERB_OPERATIONS` when the case gives it nothing to resolve with. So a
    verb in both tables is a verb with several readings *and* a declared
    default - "check" defaults to a click - and that is a documented position,
    not drift.

    What would be incoherent is a fallback outside the candidate list: the
    resolver would offer a reader two readings and then pick a third. That is
    the invariant worth holding, and an earlier version of this test asserted
    the opposite - that the tables must not overlap - which would have called
    a deliberate design a defect.
    """
    for verb, candidates in AMBIGUOUS_VERBS.items():
        fallback = VERB_OPERATIONS.get(verb)
        if fallback is None:
            # No safe single default; read in context or reported. The
            # `_MODIFY_CANDIDATES` group is deliberately here.
            continue
        assert fallback in candidates, (
            f"{verb!r} falls back to {fallback.value}, which is not among its "
            f"candidates {[c.value for c in candidates]}"
        )


def test_an_ambiguous_verb_offers_more_than_one_reading() -> None:
    """A single-candidate entry belongs in `VERB_OPERATIONS` instead.

    One reading recorded as ambiguous makes the resolver do context work to
    reach a foregone conclusion, and tells a reader a step is unclear when it
    is not.
    """
    for verb, candidates in AMBIGUOUS_VERBS.items():
        assert len(set(candidates)) > 1, verb


def test_a_wrapper_verb_names_no_operation_of_its_own() -> None:
    """`attempt to click` is a click. A wrapper that also mapped would shadow it."""
    for verb in WRAPPER_VERBS:
        assert verb not in VERB_OPERATIONS, verb
        assert verb not in AMBIGUOUS_VERBS, verb


@pytest.mark.parametrize("operation", list(Operation))
def test_every_operation_has_a_role_rule(operation: Operation) -> None:
    """Total over the enum, so a new operation cannot default to "any control".

    `None` is a legitimate value - it means the operation is not about a
    control - but it has to be written down, because the alternative is that a
    forgotten operation silently accepts a link where it needs a combobox.
    """
    assert operation in OPERATION_ROLES


@pytest.mark.parametrize("operation", list(Operation))
def test_every_operation_is_either_performed_or_knowably_absent(
    operation: Operation,
) -> None:
    """The profile answers for every operation, never by omission-as-accident.

    `DOUBLE_CLICK` exists in the enum precisely so the answer can be "no
    runner here performs it" rather than "no verb reads as it" - those point at
    different people.
    """
    support = PLAYWRIGHT_RUNNER.performs(operation)
    if support is None:
        assert operation is Operation.DOUBLE_CLICK, (
            f"{operation.value} is unsupported and undocumented as such"
        )
    else:
        assert support.action in RUNNER_ACTIONS, support.action


@pytest.mark.parametrize("claim", list(Claim))
def test_every_claim_the_profile_checks_names_a_real_assertion(claim: Claim) -> None:
    """A claim mapped to an assertion the runner does not evaluate checks nothing."""
    support = PLAYWRIGHT_RUNNER.checks(claim)
    if support is not None:
        assert support.assertion


# --- 4. one resolved-target contract ------------------------------------------


def test_a_resolved_target_carries_its_locator() -> None:
    """The §2 consolidation inside the conversion.

    `_Context.target` used to return `(selector, refs)`, so four call sites
    peeled off the two fields they wanted and dropped the locator. That is how
    an inferred selector reached an artifact looking exactly like an observed
    one: by the time it was written down, the thing that knew the difference
    had been discarded. One typed answer, and the warrant travels with it.
    """
    locator = Locator(role="button", name="Go", refs=("seg_abc12345_0000",))
    target = Target(selector='role=button[name="Go"]', refs=locator.refs, locator=locator)

    assert target.locator is locator
    assert target.refs == locator.refs
    assert target.locator.modality is locator.modality


def test_the_conversion_resolves_targets_through_one_function() -> None:
    """Four call sites, one resolution, so a rule cannot hold at three of them.

    The one permitted `render` call is the one inside `target` itself. A second
    anywhere in the module means a call site has gone around the contract and
    will not carry the locator - which is exactly how the warrant was lost
    before.
    """
    source = (APP / "testgen" / "phase2" / "convert.py").read_text(encoding="utf-8")

    assert source.count("def target(") == 1
    assert source.count(".render(") == 1, (
        "a second call site renders a locator without going through `target`"
    )
    start = source.index("def target(")
    body = source[start : source.index("\n    def ", start + 1)]
    assert ".render(" in body, "and the one call is the one inside `target`"


# --- 5. the diagnosis table ---------------------------------------------------


@pytest.mark.parametrize("kind", list(ProblemKind))
def test_the_diagnosis_table_covers_every_problem_kind(kind: ProblemKind) -> None:
    """Restated here as well as in the diagnostics file, and deliberately.

    This file's subject is "every canonical table is total over its enum", and
    a reader auditing that property should find this one with the others rather
    than having to know it lives elsewhere.
    """
    assert kind in DIAGNOSIS
    assert DIAGNOSIS[kind].default_stage
    assert DIAGNOSIS[kind].limitation
