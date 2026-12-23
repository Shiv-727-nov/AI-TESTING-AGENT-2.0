"""The assertion type registry: one declaration, read by every stage.

**The defect this exists to make impossible.** A case stated "the checkbox is
in a checked state"; the conversion had no way to express that, so it emitted
`element_visible` on the same selector - an assertion that passes whether the
box is checked or not - and the gate called the case `READY`. Nothing lied; no
single component was wrong. The vocabulary simply had a hole, and the nearest
neighbour was close enough to look like a translation.

A silent downgrade is possible whenever the set of assertions a *generator* may
write, the set a *validator* accepts and the set an *engine* evaluates are
three separate lists. This module is the one list. Generation reads it to know
what it may ask for, the conversion reads it to know what it may emit,
readiness reads it to classify what it cannot, and
`app.execution.parity` reads it to say which engine evaluates what.

**Engines, and why a type is not simply "supported".** Two engines run cases
and they are not the same code (`app.execution.parity`): the Phase 2 *service*,
which is the production path, and the *local* vendored runner, which is a
digest-pinned subset. An assertion type is therefore supported **by an engine**,
never in the abstract, and `executable_by` is the only honest question. A type
no configured engine evaluates is not emitted and not downgraded: the case is
classified `UNSUPPORTED`, which is a statement an operator can act on.

**What a registry entry owes.** Each one declares the type's canonical name,
the aliases an engine answers to, whether it needs a selector, whether it needs
a value and of what kind, and which engines evaluate it. `validate` is the
deterministic check that an expectation actually satisfies its own entry - a
`element_count` whose value is "several" is refused here rather than at the
browser, and a `element_visible` with no selector cannot become an assertion
that the page exists.

Pure: no database, no browser, no provider, no network.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

__all__ = [
    "ASSERTION_REGISTRY",
    "LOCAL_ENGINE_NAME",
    "SERVICE_ENGINE_NAME",
    "AssertionSpec",
    "ValueKind",
    "aliases_of",
    "canonical_assertion",
    "every_alias",
    "executable_by",
    "needs_selector",
    "spec_for",
    "validate_expectation",
]

#: The two engine names, matching `app.execution.parity`. Named here as plain
#: strings rather than imported, because parity reads *this* module - importing
#: back would be a cycle, and the names are the contract either way.
SERVICE_ENGINE_NAME = "service"
LOCAL_ENGINE_NAME = "local"


class ValueKind(StrEnum):
    """What an assertion's `value` has to be, when it has one at all."""

    #: No value is read. A value supplied anyway carries no information and is
    #: refused, so nobody can believe it was checked.
    NONE = "none"
    #: Any non-blank text.
    TEXT = "text"
    #: A non-negative whole number, as text (`"3"`), because the runner
    #: contract carries values as strings.
    INTEGER = "integer"
    #: A regular expression that must compile.
    PATTERN = "pattern"


_INTEGER = re.compile(r"^\d+$")


@dataclass(frozen=True)
class AssertionSpec:
    """One assertion type, completely declared.

    `engines` is the set that *evaluates* it, established by reading each
    engine's own dispatch rather than by intention. A type with an empty
    `engines` is declared and not executable anywhere, which is a legitimate
    state - it says the vocabulary knows about the claim and no engine can
    check it yet - and the gate reports it `UNSUPPORTED`.
    """

    name: str
    summary: str
    engines: frozenset[str]
    #: Alternative spellings an engine answers to. Canonicalised on the way in
    #: so one claim cannot arrive under two names and be counted twice.
    aliases: frozenset[str] = frozenset()
    selector: str = "required"
    value: ValueKind = ValueKind.TEXT
    #: What an operator should look at when this assertion fails, in the
    #: words a diagnosis uses. Kept beside the type so the two cannot drift.
    failure_hint: str = ""

    def __post_init__(self) -> None:
        if self.selector not in {"required", "optional", "forbidden"}:
            raise ValueError(f"{self.name}: selector must be required/optional/forbidden")

    @property
    def needs_selector(self) -> bool:
        return self.selector == "required"

    @property
    def accepts_selector(self) -> bool:
        return self.selector != "forbidden"

    @property
    def needs_value(self) -> bool:
        return self.value is not ValueKind.NONE

    def executable_by(self, engine: str) -> bool:
        return engine in self.engines

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "summary": self.summary,
            "selector": self.selector,
            "value": self.value.value,
            "engines": sorted(self.engines),
            "aliases": sorted(self.aliases),
        }


def _spec(
    name: str,
    summary: str,
    *,
    engines: Iterable[str],
    aliases: Iterable[str] = (),
    selector: str = "required",
    value: ValueKind = ValueKind.TEXT,
    failure_hint: str = "",
) -> AssertionSpec:
    return AssertionSpec(
        name=name,
        summary=summary,
        engines=frozenset(engines),
        aliases=frozenset(aliases),
        selector=selector,
        value=value,
        failure_hint=failure_hint,
    )


_BOTH = (SERVICE_ENGINE_NAME, LOCAL_ENGINE_NAME)
_SERVICE = (SERVICE_ENGINE_NAME,)


#: Every assertion this platform knows about, keyed by canonical name.
#:
#: **Engine membership is read, not intended.** `local` is
#: `app/execution/runner/playwright_runner.py`'s `_evaluate_expectation`
#: dispatch, which is digest-pinned and therefore fixed. `service` is
#: `backend-execution/utils/playwright_runner.py`'s `_execute_assertion`. A
#: type listed for an engine whose dispatch does not handle it is a lie that
#: `tests/test_execution_assertion_registry.py` fails on by name.
ASSERTION_REGISTRY: Mapping[str, AssertionSpec] = {
    spec.name: spec
    for spec in (
        # --- location ---------------------------------------------------
        _spec(
            "url_contains",
            "the browser's URL contains this text",
            engines=_BOTH,
            selector="forbidden",
            failure_hint="the application did not navigate where the case expects",
        ),
        _spec(
            "url_not_contains",
            "the browser's URL does not contain this text",
            engines=_BOTH,
            selector="forbidden",
        ),
        _spec(
            "url_equals",
            "the browser's URL is exactly this, ignoring a trailing slash",
            engines=_SERVICE,
            selector="forbidden",
            failure_hint="the application did not navigate where the case expects",
        ),
        _spec(
            "url_matches",
            "the browser's URL matches this regular expression",
            engines=_BOTH,
            aliases=("url_match",),
            selector="forbidden",
            value=ValueKind.PATTERN,
        ),
        # --- document ---------------------------------------------------
        _spec(
            "title_contains",
            "the page title contains this text",
            engines=_BOTH,
            aliases=("page_title_contains",),
            selector="forbidden",
        ),
        _spec(
            "title_equals",
            "the page title is exactly this",
            engines=_SERVICE,
            selector="forbidden",
        ),
        _spec(
            "no_dialog",
            "no browser dialog appeared during the case",
            engines=_BOTH,
            selector="forbidden",
            value=ValueKind.NONE,
        ),
        # --- element presence and visibility -------------------------------
        _spec(
            "element_visible",
            "the element resolves uniquely and is visible",
            engines=_BOTH,
            aliases=("visible", "assert_visible"),
            failure_hint="the element resolved and is not visible, which is the application disagreeing with the case",
        ),
        _spec(
            "element_not_visible",
            "the element is absent or not visible",
            engines=_BOTH,
            aliases=("not_visible",),
        ),
        _spec(
            "element_attached",
            "the element is present in the DOM, visible or not",
            engines=_SERVICE,
            value=ValueKind.NONE,
        ),
        _spec(
            "element_detached",
            "the element is not present in the DOM at all",
            engines=_SERVICE,
            value=ValueKind.NONE,
        ),
        _spec(
            "element_count",
            "exactly this many elements match the selector",
            engines=_SERVICE,
            value=ValueKind.INTEGER,
            failure_hint="the page shows a different number of these than the case expects",
        ),
        # --- element state --------------------------------------------------
        _spec(
            "element_enabled",
            "the element is enabled",
            engines=_SERVICE,
            value=ValueKind.NONE,
        ),
        _spec(
            "element_disabled",
            "the element is disabled",
            engines=_SERVICE,
            value=ValueKind.NONE,
        ),
        _spec(
            "element_checked",
            "the checkbox or radio is checked",
            engines=_SERVICE,
            value=ValueKind.NONE,
            failure_hint="the control is addressable and not checked, so the state change the case makes did not happen",
        ),
        _spec(
            "element_unchecked",
            "the checkbox or radio is not checked",
            engines=_SERVICE,
            value=ValueKind.NONE,
        ),
        _spec(
            "element_focused",
            "the element has keyboard focus",
            engines=_SERVICE,
            value=ValueKind.NONE,
        ),
        _spec(
            "input_value",
            "the input's current value is exactly this",
            engines=_SERVICE,
            failure_hint="the field holds something other than what the case entered or expected",
        ),
        _spec(
            "selected_option",
            "the select's chosen option is this, by value or by label",
            engines=_SERVICE,
        ),
        _spec(
            "attribute_equals",
            "the named attribute equals this, written as `name=value`",
            engines=_SERVICE,
        ),
        # --- text -----------------------------------------------------------
        _spec(
            "text_contains",
            "the element's text, or the page's, contains this",
            engines=_BOTH,
            aliases=("contains_text",),
            selector="optional",
        ),
        _spec(
            "not_text_contains",
            "the element's text, or the page's, does not contain this",
            engines=_BOTH,
            aliases=("not_contains_text",),
            selector="optional",
        ),
        _spec(
            "text_equals",
            "the element's text, trimmed, is exactly this",
            engines=_SERVICE,
            selector="optional",
        ),
    )
}

#: alias -> canonical name, including each canonical name as its own alias.
#: Built once; a duplicate alias across two types is a programming error and
#: raises on import rather than resolving to whichever came last.
_ALIAS_TO_NAME: Mapping[str, str] = {}


def _build_alias_map() -> Mapping[str, str]:
    mapping: dict[str, str] = {}
    for spec in ASSERTION_REGISTRY.values():
        for alias in (spec.name, *spec.aliases):
            existing = mapping.get(alias)
            if existing is not None and existing != spec.name:
                raise ValueError(
                    f"assertion alias {alias!r} is claimed by both {existing!r} and {spec.name!r}"
                )
            mapping[alias] = spec.name
    return mapping


_ALIAS_TO_NAME = _build_alias_map()


def canonical_assertion(name: str | None) -> str | None:
    """The canonical type `name` spells, or `None` when nothing does.

    Case and surrounding whitespace are ignored, because an engine lowercases
    before dispatching and a registry that did not would disagree with it.
    """
    if not isinstance(name, str):
        return None
    return _ALIAS_TO_NAME.get(name.strip().lower())


def spec_for(name: str | None) -> AssertionSpec | None:
    """The entry for whatever `name` spells, alias or canonical."""
    canonical = canonical_assertion(name)
    return ASSERTION_REGISTRY[canonical] if canonical is not None else None


def aliases_of(name: str) -> frozenset[str]:
    """Every spelling of one type, canonical name included."""
    spec = spec_for(name)
    return frozenset({spec.name, *spec.aliases}) if spec is not None else frozenset()


def every_alias() -> frozenset[str]:
    """Every spelling of every type. What a drift test compares against."""
    return frozenset(_ALIAS_TO_NAME)


def executable_by(engine: str) -> frozenset[str]:
    """The canonical types `engine` evaluates."""
    return frozenset(
        spec.name for spec in ASSERTION_REGISTRY.values() if spec.executable_by(engine)
    )


def needs_selector(name: str) -> bool:
    """Whether this type is vacuous without a selector."""
    spec = spec_for(name)
    return bool(spec and spec.needs_selector)


def validate_expectation(expectation: Mapping[str, Any], *, engine: str | None = None) -> list[str]:
    """Everything wrong with one expectation, as sentences. Empty when sound.

    Deterministic and total: the same expectation always produces the same
    complaints, and an unknown type produces exactly one. `engine` adds the
    executability question - a well-formed assertion no configured engine
    evaluates is still not something to run.
    """
    problems: list[str] = []
    raw_type = expectation.get("type")
    spec = spec_for(raw_type if isinstance(raw_type, str) else None)
    if spec is None:
        declared = ", ".join(sorted(ASSERTION_REGISTRY))
        return [
            f"{raw_type!r} is not an assertion type this platform declares. Declared: {declared}."
        ]

    raw_selector = expectation.get("selector")
    selector = raw_selector.strip() if isinstance(raw_selector, str) else ""
    if spec.needs_selector and not selector:
        problems.append(
            f"{spec.name!r} is about one element and carries no selector, so it would "
            "assert something about the whole document instead"
        )
    if spec.selector == "forbidden" and selector:
        problems.append(
            f"{spec.name!r} is about the page rather than an element, so a selector "
            "would not be read and must not suggest that it was"
        )

    raw_value = expectation.get("value")
    value = (
        raw_value if isinstance(raw_value, str) else ("" if raw_value is None else str(raw_value))
    )
    if spec.value is ValueKind.NONE:
        if value.strip():
            problems.append(
                f"{spec.name!r} reads no value, so {value.strip()!r} would be carried and "
                "never checked"
            )
    elif not value.strip():
        problems.append(f"{spec.name!r} needs a {spec.value.value} value and carries none")
    elif spec.value is ValueKind.INTEGER and not _INTEGER.match(value.strip()):
        problems.append(f"{spec.name!r} needs a whole number and carries {value.strip()!r}")
    elif spec.value is ValueKind.PATTERN:
        try:
            re.compile(value)
        except re.error as exc:
            problems.append(
                f"{spec.name!r} carries a regular expression that does not compile: {exc}"
            )

    if engine is not None and not spec.executable_by(engine):
        problems.append(
            f"{spec.name!r} is declared but the {engine!r} engine does not evaluate it, so a "
            "case using it cannot be run here"
        )
    return problems
