"""One assertion vocabulary, and the invariants that keep it one.

The defect this file exists for: a case stated "the checkbox is in a checked
state", the conversion had no claim for that, and it emitted `element_visible`
on the same selector - an assertion that holds whether or not the box is
checked - and the gate called the case READY. No component was wrong. The set a
generator may write, the set a validator accepts and the set an engine
evaluates were three separate lists, and the nearest neighbour was close enough
to look like a translation.

So the tests here are mostly *invariants* rather than examples: each one says
that two of those lists cannot diverge, and would fail on the next assertion
type added to one place and forgotten in another.

The engine-membership tests read each runner's own source. That is the only way
to check a claim about what an engine evaluates without running a browser, and
it fails by name when a dispatch is renamed on either side.
"""

from __future__ import annotations

import pathlib
import re

import pytest

from app.contracts.assertions import (
    ASSERTION_REGISTRY,
    LOCAL_ENGINE_NAME,
    SERVICE_ENGINE_NAME,
    ValueKind,
    aliases_of,
    canonical_assertion,
    every_alias,
    executable_by,
    spec_for,
    validate_expectation,
)
from app.execution.contract import RUNNER_EXPECTED_TYPES
from app.testgen.phase2.capabilities import (
    CLAIM_ASSERTIONS,
    PLAYWRIGHT_RUNNER,
    PLAYWRIGHT_SERVICE_RUNNER,
    profile_for_engine,
)
from app.testgen.phase2.intent import Claim

REPO = pathlib.Path(__file__).resolve().parents[1]
LOCAL_RUNNER = REPO / "app" / "execution" / "runner" / "playwright_runner.py"
SERVICE_RUNNER = REPO / "backend-execution" / "utils" / "playwright_runner.py"


# --- 1. the registry is internally consistent ---------------------------------


def test_every_alias_resolves_to_exactly_one_type() -> None:
    """An alias claimed twice would resolve to whichever was declared last."""
    for alias in every_alias():
        assert canonical_assertion(alias) in ASSERTION_REGISTRY, alias


def test_a_canonical_name_is_its_own_alias() -> None:
    for name in ASSERTION_REGISTRY:
        assert canonical_assertion(name) == name
        assert name in aliases_of(name)


def test_lookup_ignores_case_and_padding_because_engines_do() -> None:
    """Both engines lowercase and strip before dispatching."""
    assert canonical_assertion("  ELEMENT_Visible ") == "element_visible"
    assert canonical_assertion("not an assertion") is None
    assert spec_for(None) is None


def test_a_page_level_assertion_does_not_take_a_selector() -> None:
    """A selector on a URL claim would suggest a check nobody makes."""
    for name in ("url_contains", "url_equals", "title_contains", "no_dialog"):
        assert ASSERTION_REGISTRY[name].selector == "forbidden", name
        assert not ASSERTION_REGISTRY[name].needs_selector


def test_an_element_assertion_requires_the_element() -> None:
    """Without this, an absent selector becomes a claim that the page exists."""
    for name in (
        "element_visible",
        "element_not_visible",
        "element_checked",
        "element_unchecked",
        "element_enabled",
        "element_disabled",
        "element_focused",
        "input_value",
        "selected_option",
        "element_count",
    ):
        assert ASSERTION_REGISTRY[name].needs_selector, name


# --- 2. the registry and the execution contract cannot diverge -----------------


def test_the_runner_contract_is_the_registry_narrowed_to_the_local_engine() -> None:
    """`RUNNER_EXPECTED_TYPES` is derived; this is what it is derived to be.

    Asserted as a set equality rather than a containment, so a type added to
    the registry for `local` without the vendored runner evaluating it fails
    here instead of at a browser.
    """
    expected = {alias for name in executable_by(LOCAL_ENGINE_NAME) for alias in aliases_of(name)}
    assert set(RUNNER_EXPECTED_TYPES) == expected


def test_the_local_engine_claims_only_what_the_vendored_runner_dispatches() -> None:
    """Read from the pinned file, which cannot be edited to agree with us."""
    source = LOCAL_RUNNER.read_text(encoding="utf-8")
    dispatched = set(re.findall(r'"([a-z_]+)"', source.split("SUPPORTED_EXPECTATIONS")[0]))
    for name in executable_by(LOCAL_ENGINE_NAME):
        assert any(alias in dispatched for alias in aliases_of(name)), (
            f"{name} is declared executable by the local engine and its dispatch names no alias"
        )


def test_the_service_engine_claims_only_what_the_service_runner_dispatches() -> None:
    """The production engine, read the same way."""
    source = SERVICE_RUNNER.read_text(encoding="utf-8")
    for name in executable_by(SERVICE_ENGINE_NAME):
        assert name.upper() in source or f'"{name}"' in source, (
            f"{name} is declared executable by the service engine and nothing in "
            "its runner names it"
        )


def test_the_local_engine_is_a_subset_of_the_service_engine() -> None:
    """`app.execution.parity`'s central claim, asserted on the vocabulary.

    A case converted for local runs on the service; the reverse is what
    `profile_for_engine` defaults away from.
    """
    assert executable_by(LOCAL_ENGINE_NAME) <= executable_by(SERVICE_ENGINE_NAME)


# --- 3. the profiles are the registry, not a second opinion --------------------


def test_every_claim_maps_to_a_declared_assertion() -> None:
    """A claim pointing at a type nothing declares could never be checked."""
    assert set(CLAIM_ASSERTIONS) == set(Claim)
    for claim, name in CLAIM_ASSERTIONS.items():
        assert name in ASSERTION_REGISTRY, f"{claim.value} -> {name}"


@pytest.mark.parametrize(
    "profile", [PLAYWRIGHT_RUNNER, PLAYWRIGHT_SERVICE_RUNNER], ids=lambda p: p.name
)
def test_a_profile_supports_exactly_what_its_engine_evaluates(profile) -> None:
    runnable = executable_by(profile.engine)
    assert {support.assertion for support in profile.claims.values()} <= runnable
    for claim, name in CLAIM_ASSERTIONS.items():
        assert (claim in profile.claims) == (name in runnable), f"{profile.name}: {claim.value}"


@pytest.mark.parametrize(
    "profile", [PLAYWRIGHT_RUNNER, PLAYWRIGHT_SERVICE_RUNNER], ids=lambda p: p.name
)
def test_a_profile_takes_its_requirements_from_the_registry(profile) -> None:
    """Restating them is how `needs_target` came to be stated twice."""
    for claim, support in profile.claims.items():
        spec = ASSERTION_REGISTRY[CLAIM_ASSERTIONS[claim]]
        assert support.needs_target is spec.needs_selector, claim.value
        assert support.needs_value is spec.needs_value, claim.value


def test_an_unknown_engine_gets_the_vocabulary_that_runs_anywhere() -> None:
    """The default is the subset, so a converted case runs on either engine."""
    assert profile_for_engine(None) is PLAYWRIGHT_RUNNER
    assert profile_for_engine("nonsense") is PLAYWRIGHT_RUNNER
    assert profile_for_engine("SERVICE") is PLAYWRIGHT_SERVICE_RUNNER


# --- 4. the validator ----------------------------------------------------------


def test_an_undeclared_type_is_one_complaint_and_names_what_is_declared() -> None:
    problems = validate_expectation({"type": "element_sparkles", "selector": "x"})
    assert len(problems) == 1
    assert "element_visible" in problems[0]


@pytest.mark.parametrize(
    ("expectation", "fragment"),
    [
        ({"type": "element_visible", "value": "x"}, "carries no selector"),
        ({"type": "url_contains", "value": "x", "selector": "role=link"}, "must not suggest"),
        ({"type": "element_count", "selector": "x", "value": "three"}, "whole number"),
        ({"type": "element_count", "selector": "x"}, "carries none"),
        ({"type": "url_matches", "value": "([unclosed"}, "does not compile"),
        ({"type": "element_checked", "selector": "x", "value": "yes"}, "never checked"),
    ],
)
def test_a_malformed_expectation_is_refused_before_a_browser(expectation, fragment) -> None:
    problems = validate_expectation(expectation)
    assert problems, expectation
    assert any(fragment in problem for problem in problems), problems


def test_a_sound_expectation_has_nothing_wrong_with_it() -> None:
    assert validate_expectation({"type": "url_contains", "value": "/cart"}) == []
    assert (
        validate_expectation({"type": "element_checked", "selector": 'role=checkbox[name="A"]'})
        == []
    )
    assert validate_expectation({"type": "no_dialog"}) == []


def test_the_engine_question_is_separate_from_the_shape_question() -> None:
    """A well-formed assertion no engine evaluates is still not runnable here."""
    sound = {"type": "element_checked", "selector": 'role=checkbox[name="A"]'}
    assert validate_expectation(sound) == []
    assert validate_expectation(sound, engine=SERVICE_ENGINE_NAME) == []
    refused = validate_expectation(sound, engine=LOCAL_ENGINE_NAME)
    assert len(refused) == 1
    assert "does not evaluate it" in refused[0]


def test_a_value_kind_is_declared_for_every_type() -> None:
    """A type with no declared value kind would accept anything."""
    for name, spec in ASSERTION_REGISTRY.items():
        assert isinstance(spec.value, ValueKind), name
        assert spec.summary.strip(), name
        # An empty `engines` is legitimate - see the module docstring - so what
        # is asserted is that the field is a set of engine names, not that it
        # has any.
        assert isinstance(spec.engines, frozenset), name
