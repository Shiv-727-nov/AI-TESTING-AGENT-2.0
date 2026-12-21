"""The execution contract, checked against the runner that implements it.

The runner is another repository's file, reached over HTTP at run time and
vendored into `app/execution/runner/` for in-process runs.
`app.execution.contract` names its vocabulary; this module compares that name
with the runner's own source, so a synonym the runner drops or a failure code
it renames fails here with the name rather than in production with a
mis-mapped result.

Read from the vendored copy, which is the artifact this backend ships against,
exactly as `tests/test_testgen_phase2_capabilities.py` reads it for the
conversion profile. The engine's HTTP surface is a separate subject: the few
tests that read it need a real Dev C checkout beside this repository and skip
without one.

Offline throughout: no HTTP, no browser, no database.
"""

import re
from pathlib import Path

import pytest

from app.execution.contract import (
    EXECUTE_FUNCTIONAL_PATH,
    LOCATOR_CODES,
    RUNNER_ACTIONS,
    RUNNER_ASSERT_ACTIONS,
    RUNNER_CONTRACT_VERSION,
    RUNNER_EXPECTED_TYPES,
    UNSUPPORTED_CODES,
    CaseResult,
    FailureKind,
    StepResult,
)
from app.testgen.phase2 import PLAYWRIGHT_RUNNER

PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: Where a Dev C checkout may sit beside this repository, most-current first.
#:
#: Used only by the tests that read the *engine's* own HTTP surface — its
#: `routes/execute.py` — which is not vendored here and so cannot be checked
#: without a checkout. The runner's vocabulary is read from the vendored copy
#: below instead, so no test's subject depends on this layout any more.
LOCAL_ROOTS = (
    PROJECT_ROOT.parent / "ai-testing-agent-devc-execution" / "backend-execution",
    PROJECT_ROOT.parent / "ai testing execution" / "backend-execution",
)


def local_root() -> Path | None:
    """The nearest Dev C checkout, or `None` when none is beside this repo."""
    for root in LOCAL_ROOTS:
        if (root / "utils" / "playwright_runner.py").is_file():
            return root
    return None


#: The vendored copy: the runner this backend executes under
#: `EXECUTION_MODE=local`, kept byte-identical to its Phase 2 source by
#: `tests/test_execution_integration.py`.
VENDORED_RUNNER = PROJECT_ROOT / "app" / "execution" / "runner" / "playwright_runner.py"


def runner_source() -> str:
    """The runner's source, from the copy this repository ships.

    Deliberately not `git show origin/dev-c-execution:...` and not the nearest
    sibling checkout. Both made a *contract* test's subject depend on something
    outside this repository: a remote branch another developer can rewrite
    under us, or whichever clone happens to sit beside this folder on one
    machine. Either way the suite could pass here and fail there, or check a
    runner this backend does not run.

    The engine's HTTP surface is a different subject and does need a real
    checkout; the tests that read it are gated on `local_root()` and skip
    without one.
    """
    assert VENDORED_RUNNER.is_file(), f"the vendored runner is missing at {VENDORED_RUNNER}"
    return VENDORED_RUNNER.read_text(encoding="utf-8")


def names_in(source: str, constant: str) -> set[str]:
    """The string literals of a `NAME = [...]` list in the runner."""
    match = re.search(rf"^{constant}\s*=\s*\[([^\]]*)\]", source, re.MULTILINE)
    if match is None:
        return set()
    return {item.strip().strip("\"'") for item in match.group(1).split(",") if item.strip()}


# --- 1. the endpoint and the version -----------------------------------------


def test_the_endpoint_we_post_to_is_the_one_the_runner_serves() -> None:
    """`/execute/functional` runs one case. `/execute/full` also runs k6 and ZAP."""
    root = local_root()
    if root is None:
        pytest.skip("the execution clone is not beside this repository")
    route = root / "routes" / "execute.py"
    if not route.is_file():
        pytest.skip("the execution clone has no routes/execute.py")

    source = route.read_text(encoding="utf-8")

    assert '@router.post("/functional")' in source
    assert EXECUTE_FUNCTIONAL_PATH == "/execute/functional"
    assert 'router = APIRouter(prefix="/execute"' in source


def test_the_contract_version_matches_the_runner() -> None:
    """A version bump on either side is a conversation, not a surprise."""
    source = runner_source()

    declared = re.search(r"^RUNNER_CONTRACT_VERSION\s*=\s*(\d+)", source, re.MULTILINE)
    if declared is None:
        pytest.skip("this runner revision declares no contract version (v1)")
    assert int(declared.group(1)) == RUNNER_CONTRACT_VERSION


# --- 2. the vocabularies ------------------------------------------------------


def test_every_action_we_name_is_one_the_runner_dispatches() -> None:
    source = runner_source()
    dispatched = set()
    for constant in (
        "NAVIGATE_ACTIONS",
        "FILL_ACTIONS",
        "CLICK_ACTIONS",
        "WAIT_ACTIONS",
        "ASSERT_ACTIONS",
        "SELECT_ACTIONS",
        "PRESS_ACTIONS",
        "HOVER_ACTIONS",
        "SCROLL_ACTIONS",
    ):
        dispatched |= names_in(source, constant)
    if not dispatched:  # a v1 revision, which inlines the lists
        dispatched = {
            synonym.strip().strip("\"'")
            for group in re.findall(r"action_raw\s+in\s+\[([^\]]+)\]", source)
            for synonym in group.split(",")
            if synonym.strip()
        }

    assert dispatched, "the runner's action vocabulary could not be read"
    assert RUNNER_ACTIONS == dispatched, {
        "named here only": sorted(RUNNER_ACTIONS - dispatched),
        "in the runner only": sorted(dispatched - RUNNER_ACTIONS),
    }


def test_every_assertion_we_name_is_one_the_runner_evaluates() -> None:
    source = runner_source()
    evaluated = set()
    for constant in (
        "URL_CONTAINS",
        "URL_NOT_CONTAINS",
        "URL_MATCHES",
        "TITLE_CONTAINS",
        "ELEMENT_VISIBLE",
        "ELEMENT_NOT_VISIBLE",
        "TEXT_CONTAINS",
        "NOT_TEXT_CONTAINS",
        "NO_DIALOG",
    ):
        evaluated |= names_in(source, constant)
    if not evaluated:  # pragma: no cover - a v1 revision
        evaluated = {
            synonym.strip().strip("\"'")
            for group in re.findall(r"exp_type\s+in\s+\[([^\]]+)\]", source)
            for synonym in group.split(",")
            if synonym.strip()
        } | set(re.findall(r'exp_type\s*==\s*"([^"]+)"', source))

    assert evaluated, "the runner's assertion vocabulary could not be read"
    assert RUNNER_EXPECTED_TYPES == evaluated, {
        "named here only": sorted(RUNNER_EXPECTED_TYPES - evaluated),
        "in the runner only": sorted(evaluated - RUNNER_EXPECTED_TYPES),
    }


def test_phase_two_emits_only_what_the_runner_dispatches() -> None:
    """The join between the two integrations: conversion and execution agree."""
    emitted_actions = {support.action for support in PLAYWRIGHT_RUNNER.operations.values()}
    emitted_claims = {support.assertion for support in PLAYWRIGHT_RUNNER.claims.values()}

    assert emitted_actions <= RUNNER_ACTIONS
    assert emitted_claims <= RUNNER_EXPECTED_TYPES


def test_the_failure_kinds_and_codes_are_the_runner_s_own() -> None:
    source = runner_source()
    kinds = set(
        re.findall(
            r'^(?:ASSERTION_FAILED|AUTOMATION_ERROR|ENVIRONMENT_ERROR)\s*=\s*"([^"]+)"',
            source,
            re.MULTILINE,
        )
    )
    if not kinds:
        pytest.skip("this runner revision does not classify failures (v1)")

    assert kinds == {kind.value for kind in FailureKind if kind is not FailureKind.UNCLASSIFIED}

    codes = names_in(source, "FAILURE_CODES") or {
        item.strip().strip("\"'")
        for item in re.search(r"FAILURE_CODES\s*=\s*\(([^)]*)\)", source, re.DOTALL)
        .group(1)
        .split(",")
        if item.strip()
    }
    assert LOCATOR_CODES <= codes, sorted(LOCATOR_CODES - codes)
    assert UNSUPPORTED_CODES <= codes, sorted(UNSUPPORTED_CODES - codes)


# --- 3. reading a response ----------------------------------------------------


def test_a_full_result_is_read_into_the_contract_types() -> None:
    payload = {
        "test_id": "QA-001",
        "name": "signs in",
        "status": "failed",
        "evidence_dir": "/evidence/QA-001_1",
        "screenshots": ["/evidence/QA-001_1/step_1_before.png"],
        "video_url": "",
        "runner_contract_version": 2,
        "error": "3 elements match",
        "failure": {
            "kind": "automation_error",
            "code": "locator_ambiguous",
            "detail": "3 elements match 'button.save'",
            "selector": "button.save",
            "candidates": 3,
            "step": 2,
            "action": "click",
        },
        "steps": [
            {"step": 1, "action": "goto", "status": "passed"},
            {
                "step": 2,
                "action": "click",
                "status": "failed",
                "error": "3 elements match",
                "kind": "automation_error",
                "code": "locator_ambiguous",
                "selector": "button.save",
                "candidates": 3,
            },
        ],
    }

    result = CaseResult.read(payload)

    assert result.test_id == "QA-001"
    assert result.failure_kind is FailureKind.AUTOMATION_ERROR
    assert result.failure_code == "locator_ambiguous"
    assert result.failure_candidates == 3
    assert result.contract_version == 2
    assert [step.status for step in result.steps] == ["passed", "failed"]
    assert result.failed_steps[0].selector == "button.save"
    assert result.unknown_keys == ()


def test_an_unexpected_key_is_kept_rather_than_dropped() -> None:
    """Drift should be visible in a diagnostic, not silently ignored."""
    result = CaseResult.read({"test_id": "X", "status": "passed", "debug_blob": "/x"})

    assert result.unknown_keys == ("debug_blob",)


def test_a_partial_response_does_not_raise() -> None:
    """A changed contract must be reported by the mapping, not crash the run."""
    result = CaseResult.read({})

    assert result.test_id == ""
    assert result.status == ""
    assert result.steps == ()
    assert result.failure_kind is None


def test_the_runner_id_key_is_accepted_in_both_spellings() -> None:
    """Phase 2 emits `id`; the runner echoes `test_id`."""
    assert CaseResult.read({"id": "QA-7", "status": "passed"}).test_id == "QA-7"
    assert CaseResult.read({"test_id": "QA-8", "status": "passed"}).test_id == "QA-8"
    assert CaseResult.read({"status": "passed"}, fallback_test_id="QA-9").test_id == "QA-9"


def test_an_unclassified_kind_is_named_rather_than_guessed() -> None:
    assert FailureKind.read("something_new") is FailureKind.UNCLASSIFIED
    assert FailureKind.read(None) is FailureKind.UNCLASSIFIED
    assert FailureKind.read("assertion_failed") is FailureKind.ASSERTION_FAILED


def test_a_step_result_round_trips_without_inventing_fields() -> None:
    step = StepResult.read({"step": "Expected 1", "action": "url_contains", "status": "passed"})

    assert step.to_dict() == {
        "step": "Expected 1",
        "action": "url_contains",
        "status": "passed",
    }
    assert step.passed


def test_the_assertion_actions_are_the_runners_own() -> None:
    """`ASSERT_ACTIONS` is read, not assumed.

    The result mapping treats a passing step with one of these actions as a
    verified assertion, which is what lets a case carry its whole verification
    in an inspection step. A verb added to or removed from the runner's list
    changes which steps count as checks, so the drift has to fail here.
    """
    declared = names_in(runner_source(), "ASSERT_ACTIONS")

    assert declared, "the runner must declare its assertion actions"
    assert RUNNER_ASSERT_ACTIONS == declared
    # And every one of them is dispatchable at all.
    assert RUNNER_ASSERT_ACTIONS <= RUNNER_ACTIONS
