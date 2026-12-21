"""The capability layer: one runner's vocabulary, and drift away from it.

Two jobs, and the second is the reason this module exists.

**Contract.** `PLAYWRIGHT_RUNNER` claims to describe the runner this backend
executes. `test_the_profile_does_not_drift_from_the_real_runner` reads that
runner and checks the claim: every action the profile would emit is one the
runner dispatches, every assertion type is one it evaluates, and the step
fields the conversion writes are the ones it reads. Nothing else in the suite
can catch a runner that changes under us.

The runner it reads is the vendored copy in `app/execution/runner/`, because
that is the module `EXECUTION_MODE=local` imports and the one
`app.execution.mapping` turns into reported statuses.
`tests/test_execution_integration.py` keeps that copy byte-identical to its
Phase 2 source, so reading it here is reading the real thing.

These tests used to read `origin/dev-c-execution:backend-execution/utils/playwright_runner.py`
instead — a *mutable remote branch*. That made the result of this suite depend
on what someone else had last pushed to an unmerged branch: when that branch
moved to a differently-shaped runner, three tests here failed without a line
of this repository changing, and in a fresh clone they skipped instead. A
contract test must read the artifact this code ships against, which is the
vendored copy.

**Independence.** The conversion is supposed to be driven by the profile
rather than by knowledge of Playwright, and the way to prove that is to
convert the same suite for a runner that is not Playwright. The profiles below
are deliberately odd - one that can only click, one that spells locators as
XPath, one that navigates on its own, one that cannot check a claim this suite
makes - and the assertions are about the conversion *following* them. A new
runner is a profile; if these pass, that is true.
"""

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from app.testgen.phase2 import (
    PLAYWRIGHT_RUNNER,
    Claim,
    ClaimSupport,
    ExportTier,
    LocatorSyntax,
    Operation,
    OperationSupport,
    ProblemKind,
    Readiness,
    RunnerProfile,
    convert_suite,
)
from tests.test_testgen_phase2 import (
    REF,
    flow_with,
    qa_case,
    suite_with,
    walkthrough_segments,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: The runner this backend executes. Vendored from the Phase 2 engine and kept
#: byte-identical by `tests/test_execution_integration.py`, so it is the real
#: artifact rather than a copy that can drift — and it is in this repository,
#: so no remote ref, no fetch and no sibling checkout decides what this
#: contract test sees.
RUNNER_RELATIVE_PATH = "app/execution/runner/playwright_runner.py"
RUNNER_PATH = PROJECT_ROOT / RUNNER_RELATIVE_PATH


def runner_source() -> str:
    """The vendored runner's source."""
    assert RUNNER_PATH.exists(), f"the vendored runner is missing at {RUNNER_PATH}"
    return RUNNER_PATH.read_text(encoding="utf-8")


# --- 1. drift between the profile and the runner it names ----------------------


def test_the_profile_does_not_drift_from_the_real_runner() -> None:
    """Every action and assertion the profile emits, the runner dispatches.

    Read from the runner's own `SUPPORTED_ACTIONS` and `SUPPORTED_EXPECTATIONS`
    rather than scraped out of its branch literals. The runner declares both as
    module constants and refuses anything outside them with
    `unsupported_action` / `unsupported_assertion`, so the constants *are* the
    vocabulary — and comparing against them cannot quietly yield an empty set
    the way a regex over `action_raw in [...]` did once the dispatcher was
    refactored onto named tuples.

    If the runner drops a synonym or renames an assertion, this fails with the
    name, which is the whole point of declaring capabilities as data.
    """
    from app.execution.runner.playwright_runner import (
        SUPPORTED_ACTIONS,
        SUPPORTED_EXPECTATIONS,
    )

    dispatched = set(SUPPORTED_ACTIONS)
    evaluated = set(SUPPORTED_EXPECTATIONS)

    assert dispatched, "the runner declares no actions"
    assert evaluated, "the runner declares no assertion types"

    missing_actions = PLAYWRIGHT_RUNNER.actions - dispatched
    missing_assertions = PLAYWRIGHT_RUNNER.assertions - evaluated

    assert not missing_actions, f"the runner no longer dispatches {missing_actions}"
    assert not missing_assertions, f"the runner no longer checks {missing_assertions}"


def test_the_runner_still_reads_the_step_fields_the_conversion_writes() -> None:
    """`selector` and `value` are the keys a step is read through."""
    source = runner_source()

    for field in ('step.get("selector")', 'step.get("value")'):
        assert field in source, f"the runner no longer reads {field}"
    assert 'test_case.get("steps"' in source
    assert 'test_case.get("expected"' in source
    for key in ("test_id", "id", "name"):
        assert f'test_case.get("{key}"' in source


def test_the_runner_still_does_not_navigate_on_its_own() -> None:
    """The profile says it does not, and the artifact depends on that.

    `url` is read inside the navigate branch as a fallback target and nowhere
    else, so a case without an opening navigation would run against a blank
    page. If this ever stops being true the profile's `navigates_implicitly`
    should change, and the synthetic step should stop being emitted.

    Checked structurally rather than by text position: every `page.goto` has to
    sit inside the per-step dispatcher, and the function that orchestrates a
    case must contain none of its own. The previous form split the source at
    the first read of `steps` and asserted no `page.goto` appeared before it,
    which says nothing about execution order once a helper is *defined* above
    its caller - as `_perform_step` now is.
    """
    source = runner_source()

    assert PLAYWRIGHT_RUNNER.navigates_implicitly is False
    reads_url = source.count('test_case.get("url")')
    assert reads_url == 1, f"`url` is read {reads_url} times; the profile assumes one"

    tree = ast.parse(source)
    functions = [
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]

    def navigates(name: str) -> bool:
        for node in functions:
            if node.name != name:
                continue
            return any(
                isinstance(call.func, ast.Attribute) and call.func.attr == "goto"
                for call in ast.walk(node)
                if isinstance(call, ast.Call)
            )
        raise AssertionError(f"the runner no longer defines {name}()")

    assert navigates("_perform_step"), "navigation left the per-step dispatcher"
    assert not navigates("run_test_case"), "the runner opens a page outside its steps"

    # And nowhere else either: a goto in a third function would navigate
    # without a step having asked for it.
    navigating = {node.name for node in functions if navigates(node.name)}
    assert navigating == {"_perform_step"}, f"page.goto also appears in {navigating}"


def test_the_profile_describes_what_it_cannot_do() -> None:
    """A capability gap is reportable data, not an absence in the code."""
    described = PLAYWRIGHT_RUNNER.describe()

    assert described["runner"] == "playwright"
    # The profile names the vendored module it was written against, and that
    # module is the one this repository actually ships and runs.
    assert described["contract_source"] == RUNNER_RELATIVE_PATH
    assert (PROJECT_ROOT / described["contract_source"]).is_file()
    assert set(described["operations"]) | set(described["unsupported_operations"]) == {
        operation.value for operation in Operation
    }
    assert set(described["claims"]) | set(described["unsupported_claims"]) == {
        claim.value for claim in Claim
    }
    assert described["caveats"], "the runner's own quirks travel with the report"
    assert json.dumps(described), "the description is serialisable for the report"


# --- 2. the conversion follows the profile, whatever the profile says ----------


def minimal_profile(**overrides: Any) -> RunnerProfile:
    """A runner that can navigate and click, and nothing else."""
    defaults: dict[str, Any] = {
        "name": "minimal",
        "contract_source": "test://minimal",
        "locators": LocatorSyntax(role_name_template="{role}:{name}"),
        "operations": {
            Operation.NAVIGATE: OperationSupport(
                action="open", needs_value=True, accepts_target=False
            ),
            Operation.CLICK: OperationSupport(action="tap", needs_target=True, accepts_value=False),
        },
        "claims": {Claim.LOCATION_CONTAINS: ClaimSupport(assertion="path_includes")},
    }
    defaults.update(overrides)
    return RunnerProfile(**defaults)


def click_case(**overrides: Any) -> dict[str, Any]:
    base = qa_case(
        steps=[{"action": "Click the Log in button"}],
        expected_result="The user is redirected to /dashboard.html",
    )
    base.update(overrides)
    return base


def convert_for(profile: RunnerProfile, *cases: dict[str, Any]) -> Any:
    return convert_suite(
        suite_with(*(cases or (click_case(),))),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
        runner=profile,
    )


def test_a_case_converts_for_a_runner_with_its_own_vocabulary() -> None:
    """The action names come from the profile, not from this package."""
    report = convert_for(minimal_profile())

    case = report.cases[0]
    assert [step.to_dict() for step in case.steps] == [
        {"action": "open", "value": "http://localhost:8001/"},
        {"action": "tap", "selector": "button:Log in"},
    ]
    assert [e.to_dict() for e in case.expected] == [
        {"type": "path_includes", "value": "/dashboard.html"}
    ]


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ('role={role}[name="{name}"]', 'role=button[name="Log in"]'),
        ("{role}:{name}", "button:Log in"),
        (
            '//*[@role="{role}" and @aria-label="{name}"]',
            '//*[@role="button" and @aria-label="Log in"]',
        ),
        ("getByRole('{role}', {{ name: '{name}' }})", "getByRole('button', { name: 'Log in' })"),
    ],
)
def test_a_target_is_spelled_the_way_its_runner_spells_targets(
    template: str, expected: str
) -> None:
    """One resolution, many syntaxes: the evidence is the role and the name."""
    report = convert_for(minimal_profile(locators=LocatorSyntax(role_name_template=template)))

    assert report.cases[0].steps[1].selector == expected


def test_a_runner_that_cannot_spell_a_target_resolves_none() -> None:
    """Reported as a missing target rather than handed a string it cannot parse."""
    report = convert_for(minimal_profile(locators=LocatorSyntax()))

    assert report.artifact() == []
    assert ProblemKind.MISSING_LOCATOR in {p.kind for p in report.problems}


def test_a_runner_that_navigates_implicitly_gets_no_opening_step() -> None:
    """The synthetic navigation exists for runners that need it, and only them."""
    report = convert_for(minimal_profile(navigates_implicitly=True))

    case = report.cases[0]
    assert [step.action for step in case.steps] == ["tap"]
    assert case.url == "http://localhost:8001/", "the URL is still declared"


@pytest.mark.parametrize(
    ("action", "operation"),
    [
        ("Enter the Email", "enter_text"),
        ("Select the Email", "choose_option"),
        ("Hover over the Log in button", "hover"),
        ("Press the shortcut", "press_key"),
        ("Scroll down the page", "scroll"),
        ("Wait for the Log in button", "wait"),
        ("Verify the page shows 'Welcome'", "inspect"),
    ],
)
def test_an_operation_the_runner_lacks_is_a_reported_capability_gap(
    action: str, operation: str
) -> None:
    """Never substituted. A runner that cannot type does not click instead.

    This is the failure mode the layering is for: the step is read as the
    operation it is, the profile says it cannot perform it, and the report
    names the operation and the runner. The canonical case is untouched and
    another runner may well take it.
    """
    report = convert_for(
        minimal_profile(),
        qa_case(steps=[{"action": action, "test_data": "x"}]),
    )

    problem = next(p for p in report.problems if p.kind is ProblemKind.UNSUPPORTED_CAPABILITY)
    assert operation in problem.detail
    assert "minimal" in problem.detail
    assert report.artifact(ExportTier.WITH_EXPLORATORY) == []
    assert report.outcomes[0].readiness is Readiness.MANUAL_ONLY


def test_a_claim_the_runner_cannot_check_leaves_an_exploratory_case() -> None:
    """The steps are faithful; the verification is not available here."""
    report = convert_for(
        minimal_profile(claims={}),
        click_case(expected_result="The user is redirected to /dashboard.html"),
    )

    outcome = report.outcomes[0]
    assert outcome.readiness is Readiness.EXPLORATORY
    assert outcome.case is not None and outcome.case.expected == ()
    assert report.artifact() == []
    assert len(report.artifact(ExportTier.WITH_EXPLORATORY)) == 1
    assert ProblemKind.UNMAPPABLE_EXPECTED_RESULT in {p.kind for p in report.problems}


def test_a_profile_may_rename_an_assertion_without_touching_the_conversion() -> None:
    """Claims are canonical; assertion names belong to the runner."""
    renamed = minimal_profile(
        claims={Claim.LOCATION_CONTAINS: ClaimSupport(assertion="urlShouldContain")}
    )

    report = convert_for(renamed)

    assert [e.type for e in report.cases[0].expected] == ["urlShouldContain"]


def test_an_assertion_the_profile_marks_as_needing_a_target_is_not_emitted_blind() -> None:
    """A runner whose location check needs a selector would check the page.

    The profile says what an assertion needs to be meaningful, and a claim that
    cannot be given it is reported rather than emitted - which is how a vacuous
    assertion is prevented generally rather than per claim.
    """
    strict = minimal_profile(
        claims={Claim.LOCATION_CONTAINS: ClaimSupport(assertion="path_includes", needs_target=True)}
    )

    report = convert_for(strict)

    assert report.outcomes[0].case is not None
    assert report.outcomes[0].case.expected == ()
    assert report.outcomes[0].readiness is Readiness.EXPLORATORY


def test_two_profiles_convert_the_same_suite_independently() -> None:
    """No shared state, no cross-talk: conversion is a function of its inputs."""
    suite = suite_with(click_case())
    flow = flow_with("home", screen_refs=[REF])
    segments = walkthrough_segments()

    first = convert_suite(suite, flow, segments, runner=PLAYWRIGHT_RUNNER)
    second = convert_suite(suite, flow, segments, runner=minimal_profile())
    again = convert_suite(suite, flow, segments, runner=PLAYWRIGHT_RUNNER)

    assert first.artifact() != second.artifact()
    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(
        again.to_dict(), sort_keys=True
    )
    assert first.runner is PLAYWRIGHT_RUNNER
    assert second.to_dict()["runner_capabilities"]["runner"] == "minimal"


def test_the_default_runner_is_the_playwright_profile() -> None:
    """Backward compatible: the existing call site passes no runner at all."""
    report = convert_suite(
        suite_with(click_case()), flow_with("home", screen_refs=[REF]), walkthrough_segments()
    )

    assert report.runner is PLAYWRIGHT_RUNNER
    assert report.cases[0].steps[0].action == "goto"
