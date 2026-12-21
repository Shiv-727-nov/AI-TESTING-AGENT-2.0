"""The two execution engines, and the drift between them.

`EXECUTION_MODE=http` dispatches to the Phase 2 service; `local` drives the
vendored single-file runner in this process. They are **different code** — the
vendored copy came from an earlier generation of the engine, which is now four
packages rather than one file — so `test_the_vendored_runner_is_byte_identical_
to_the_phase_two_source` can no longer hold and skips when no sibling checkout
exists, which is to say always, in the integrated layout.

This module replaces that vacuous check with the two properties that actually
have to hold:

1. **The vendored file does not change without someone deciding it should.**
   A digest pinned in `app.execution.parity`, so an edit to the copy — the
   failure mode the README warns about and nothing enforced — fails here.
2. **Local is a subset of the service, not a variant.** Same contract version,
   same failure vocabulary, and nothing the conversion emits is outside what the
   vendored runner implements. That last one is what makes a verdict independent
   of the transport that carried it.

Section 3 compares against the in-repo Phase 2 contracts directly, which is
possible here and was not when the two lived in separate repositories.

Offline: no browser, no HTTP, no database.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from app.execution.configuration import runner_capabilities
from app.execution.contract import (
    RUNNER_ACTIONS,
    RUNNER_CONTRACT_VERSION,
    RUNNER_EXPECTED_TYPES,
    FailureKind,
)
from app.execution.parity import (
    LOCAL_ENGINE,
    PINNED_VENDORED_DIGEST,
    SERVICE_ENGINE,
    engine_for_mode,
    local_mode_gaps,
    vendored_runner_digest,
)
from app.testgen.phase2 import PLAYWRIGHT_RUNNER

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHASE2_ROOT = PROJECT_ROOT / "backend-execution"


# --- 1. the vendored copy is pinned ---------------------------------------------


def test_the_vendored_runner_matches_its_pinned_digest() -> None:
    """The copy in `app/execution/runner/` has not been edited in place.

    It exists so the engine can be driven in-process; it is not a place to fix
    the runner. Byte-identity to a Phase 2 checkout cannot be asserted any more
    — the engine is no longer one file — so what is enforced instead is that the
    bytes do not move without the digest moving with them.

    If this fails and the change was deliberate, update `PINNED_VENDORED_DIGEST`
    in `app.execution.parity` in the same commit, and say in the message what
    behaviour changed and why `local` mode now differs from what it was.
    """
    assert vendored_runner_digest() == PINNED_VENDORED_DIGEST, (
        "app/execution/runner/playwright_runner.py has changed. If that was "
        "intended, update PINNED_VENDORED_DIGEST in app/execution/parity.py; if "
        "it was not, restore the file."
    )


def test_the_vendored_runner_still_reports_the_contract_this_backend_reads() -> None:
    text = (PROJECT_ROOT / "app" / "execution" / "runner" / "playwright_runner.py").read_text(
        encoding="utf-8"
    )
    assert f"RUNNER_CONTRACT_VERSION = {RUNNER_CONTRACT_VERSION}" in text


# --- 2. local is a subset of the service ------------------------------------------


def test_the_two_engines_are_described_distinctly() -> None:
    """Reporting one engine's facts for both is the bug this prevents.

    `runner_capabilities()` used to say "the runner launches headless Chromium.
    Firefox and WebKit are not wired up" in every mode — true of `local`, false
    of the service that `http` (the default) calls, and shown on the Execution
    Setup screen either way.
    """
    assert engine_for_mode("local") is LOCAL_ENGINE
    assert engine_for_mode("http") is SERVICE_ENGINE
    assert set(LOCAL_ENGINE.browsers) < set(SERVICE_ENGINE.browsers), "local is a subset"
    assert not LOCAL_ENGINE.human_in_the_loop
    assert SERVICE_ENGINE.human_in_the_loop


@pytest.mark.parametrize(("mode", "expected"), [("http", 0), ("local", len(local_mode_gaps()))])
def test_capabilities_report_what_the_selected_mode_withholds(mode: str, expected: int) -> None:
    capabilities = runner_capabilities(mode)

    assert capabilities.engine["mode"] == mode
    assert len(capabilities.engine_gaps) == expected
    assert "engine" in capabilities.to_dict()


def test_local_mode_names_the_browser_it_actually_runs() -> None:
    assert runner_capabilities("local").browser == "Chromium"
    assert "Firefox" in runner_capabilities("http").browser


def test_every_declared_gap_states_a_consequence() -> None:
    """A gap with no consequence is a note; one with a consequence is a warning
    an operator can act on."""
    for gap in local_mode_gaps():
        assert gap["capability"] and gap["service"] and gap["local"]
        assert len(gap["consequence"]) > 40, gap["capability"]


def test_the_vocabularies_do_not_depend_on_the_mode() -> None:
    """The property that makes a verdict transport-independent.

    Phase 1 converts against one profile and dispatches it through either
    transport, so if the two modes advertised different vocabularies a case
    would mean different things depending on `EXECUTION_MODE`.
    """
    http_caps = runner_capabilities("http")
    local_caps = runner_capabilities("local")

    assert http_caps.actions == local_caps.actions
    assert http_caps.assertions == local_caps.assertions
    assert http_caps.emitted_actions == local_caps.emitted_actions
    assert http_caps.emitted_assertions == local_caps.emitted_assertions
    assert http_caps.contract_version == local_caps.contract_version


def test_nothing_emitted_is_outside_what_the_vendored_runner_implements() -> None:
    """The guard that keeps `local` safe to select.

    `PLAYWRIGHT_RUNNER` is the profile `app.testgen.phase2.convert` emits
    against. If it ever grew an operation only the newer service implements,
    `local` would meet it as `unsupported_action` — reported, never passed, but
    a run lost at full cost. This fails first instead.
    """
    emitted_actions = {support.action for support in PLAYWRIGHT_RUNNER.operations.values()}
    emitted_assertions = {support.assertion for support in PLAYWRIGHT_RUNNER.claims.values()}

    assert emitted_actions <= set(RUNNER_ACTIONS), (
        "the conversion emits an action the vendored runner does not dispatch: "
        f"{sorted(emitted_actions - set(RUNNER_ACTIONS))}"
    )
    assert emitted_assertions <= set(RUNNER_EXPECTED_TYPES), (
        "the conversion emits an assertion the vendored runner does not evaluate: "
        f"{sorted(emitted_assertions - set(RUNNER_EXPECTED_TYPES))}"
    )


# --- 3. against the in-repo Phase 2 contracts ---------------------------------------


def _phase2_contracts():
    """`backend-execution/contracts/` imported as a package, or `None`.

    **Not by putting `backend-execution` on `sys.path`.** That directory has a
    top-level `config.py`, which would shadow this project's own `config` on any
    later import in the same session — a failure that would surface somewhere
    else entirely.

    So only the `contracts` package is published, with its `__path__` pointed at
    the Phase 2 directory. `runner_contract` does `from contracts.schemas import
    ...`, which then resolves normally, and nothing else from
    `backend-execution` becomes importable.

    Absent or unimportable is a skip: this suite has to pass in a checkout that
    carries only the Phase 1 backend.
    """
    package_dir = PHASE2_ROOT / "contracts"
    if not (package_dir / "runner_contract.py").is_file():
        return None
    if not (package_dir / "schemas.py").is_file():
        return None

    if "contracts" not in sys.modules:
        # A *synthetic* package: `__path__` only, with the real `__init__.py`
        # deliberately not executed. That file imports `contracts.validator`,
        # which imports `core.security` from `backend-execution` — so running it
        # would pull in the whole service tree and fail. The two contract
        # modules read here have no such dependency.
        package = types.ModuleType("contracts")
        package.__path__ = [str(package_dir)]  # type: ignore[attr-defined]
        sys.modules["contracts"] = package
    try:
        from contracts import runner_contract, schemas
    except Exception:  # noqa: BLE001 - any import failure is a skip, not a test failure
        return None
    return {"_phase2_runner_contract": runner_contract, "_phase2_schemas": schemas}


@pytest.fixture(scope="module")
def phase2():
    contracts = _phase2_contracts()
    if contracts is None:
        pytest.skip("the Phase 2 contracts are not importable from this checkout")
    return contracts


def test_both_engines_report_the_same_contract_version(phase2) -> None:
    """A result whose contract version is not the one we know is INCONCLUSIVE,
    so the two engines agreeing on it is what lets either be read at all."""
    assert phase2["_phase2_runner_contract"].RUNNER_CONTRACT_VERSION == RUNNER_CONTRACT_VERSION


def test_every_kind_the_service_emits_is_one_this_backend_reads(phase2) -> None:
    """`app.execution.mapping` branches on these, so a kind the service emits
    and this backend does not know would be read as an unreadable answer and
    recorded as INCONCLUSIVE — a verdict lost to a vocabulary mismatch.

    Asserted as containment rather than equality, because the two sets are
    deliberately not equal: this backend adds `UNCLASSIFIED`, which is its own
    sentinel for "the runner reported a failure without saying what kind" and
    is never emitted by either engine. Equality would be the wrong claim and
    would fail the day a reader-side sentinel is added.
    """
    service_kinds = {kind.value for kind in phase2["_phase2_runner_contract"].FailureKind}
    readable = {kind.value for kind in FailureKind}

    assert service_kinds <= readable, (
        "the execution service emits a failure kind this backend cannot read: "
        f"{sorted(service_kinds - readable)}"
    )
    assert readable - service_kinds == {FailureKind.UNCLASSIFIED.value}, (
        "the only kind this backend has beyond the service's must be its own "
        "sentinel; anything else is a vocabulary that has drifted"
    )


def test_the_assertion_label_prefix_is_shared(phase2) -> None:
    """`Expected N` is how a verified assertion is recognised in a result, by
    both this backend's mapping and the service's own reporter."""
    from app.execution.mapping import _ASSERTION_LABEL

    assert phase2["_phase2_runner_contract"].ASSERTION_LABEL_PREFIX == _ASSERTION_LABEL


def test_the_service_implements_everything_local_does(phase2) -> None:
    """Local must never be able to do something the service cannot.

    Checked through the service's *canonical* vocabulary plus its adapter: the
    service normalizes synonyms (`goto`, `open` and `navigate` are one canonical
    `navigate`), so the comparison is of meanings rather than spellings.
    """
    schemas = phase2["_phase2_schemas"]
    canonical_actions = {action.value for action in schemas.UIActionType}
    canonical_assertions = {assertion.value for assertion in schemas.AssertionType}

    # The families this backend's contract groups synonyms into, mapped onto the
    # service's canonical names. Written out because the mapping is the claim.
    from app.execution.contract import (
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

    families = {
        "navigate": RUNNER_NAVIGATE_ACTIONS,
        "fill": RUNNER_FILL_ACTIONS,
        "click": RUNNER_CLICK_ACTIONS,
        "wait_for": RUNNER_WAIT_ACTIONS,
        "assert": RUNNER_ASSERT_ACTIONS,
        "select": RUNNER_SELECT_ACTIONS,
        "press": RUNNER_PRESS_ACTIONS,
        "hover": RUNNER_HOVER_ACTIONS,
        "scroll": RUNNER_SCROLL_ACTIONS,
    }
    assert set().union(*families.values()) == set(RUNNER_ACTIONS), (
        "a vendored action is in no family, so this comparison would miss it"
    )
    missing = {name for name in families if name not in canonical_actions}
    assert not missing, f"the service has no canonical action for: {sorted(missing)}"

    # Assertions, by the canonical name each vendored synonym means.
    assertion_meanings = {
        "url_contains": "url_contains",
        "url_not_contains": "url_not_contains",
        "url_matches": "url_matches",
        "url_match": "url_matches",
        "title_contains": "title_contains",
        "page_title_contains": "title_contains",
        "element_visible": "element_visible",
        "visible": "element_visible",
        "assert_visible": "element_visible",
        "element_not_visible": "element_not_visible",
        "not_visible": "element_not_visible",
        "text_contains": "text_contains",
        "contains_text": "text_contains",
        "not_text_contains": "not_text_contains",
        "not_contains_text": "not_text_contains",
        "no_dialog": "no_dialog",
    }
    assert set(assertion_meanings) == set(RUNNER_EXPECTED_TYPES), (
        "a vendored assertion has no stated meaning, so it would not be compared"
    )
    unsupported = set(assertion_meanings.values()) - canonical_assertions
    assert not unsupported, f"the service cannot evaluate: {sorted(unsupported)}"


def test_the_service_is_a_strict_superset(phase2) -> None:
    """Recorded, not merely believed: the service evaluates assertions the
    vendored copy does not, which is exactly why `http` is the canonical path
    and `local` is the offline one."""
    schemas = phase2["_phase2_schemas"]
    canonical_assertions = {assertion.value for assertion in schemas.AssertionType}

    beyond_local = canonical_assertions - {
        "url_contains",
        "url_not_contains",
        "url_matches",
        "title_contains",
        "element_visible",
        "element_not_visible",
        "text_contains",
        "not_text_contains",
        "no_dialog",
    }
    assert beyond_local, "the service was expected to support more than the vendored runner"
    # Named so a reader knows what choosing `local` gives up.
    assert {"attribute_equals", "element_enabled", "text_equals", "url_equals"} <= beyond_local
