"""The locator ladder: which ground is used, and what is refused.

A capture records several facts about a control, and they are not equally
durable. `Locator.render` picks the strongest available, in the order the brief
asks for — accessible role and name, then a test id, a placeholder, an id, and
only then a CSS selector an author wrote down.

Two refusals matter more than the order:

* a control with **no usable ground** gets no selector at all, rather than one
  assembled from whatever was to hand. A selector that looks grounded and
  matches nothing is worse than an unresolved step, because the step is
  reported and the selector is believed.
* an **alias never merges into a different control**. A test id that happens to
  fold to the same key as another control's accessible name would otherwise
  produce one locator claiming that control's role and name with this one's
  test id — a target assembled from two elements.

Pure: no browser, no database, no provider.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from app.testgen.phase2.capabilities import PLAYWRIGHT_RUNNER
from app.testgen.phase2.evidence import EvidenceIndex, Locator

SYNTAX = PLAYWRIGHT_RUNNER.locators


def _segment(controls: list[dict[str, Any]], links: list[dict[str, Any]] | None = None) -> Any:
    """One recorded screen, in the shape the walkthrough adapter writes."""

    class Segment:
        segment_id = "seg_rec_0000"
        text = 'Screen "Home" at /.'
        metadata: ClassVar[dict[str, Any]] = {
            "input_format": "walkthrough",
            "capture_version": 1,
            "observation_index": 0,
            "observation_kind": "screen",
            "screen_key": "home",
            "url": "https://app.example.test/",
            "control_count": len(controls),
            "controls": controls,
            "links": links or [],
        }

    return Segment()


# --- the ladder ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("locator", "strategy", "selector"),
    [
        (
            Locator(role="button", name="Sign in"),
            "role_name",
            'role=button[name="Sign in"]',
        ),
        (
            Locator(role="textbox", name="q", accessible_name=False, test_id="search-input"),
            "test_id",
            "data-testid=search-input",
        ),
        (
            Locator(role="textbox", name="q", accessible_name=False, placeholder="Search"),
            "placeholder",
            '[placeholder="Search"]',
        ),
        (
            Locator(role="textbox", name="q", accessible_name=False, dom_id="query"),
            "dom_id",
            "#query",
        ),
        (Locator(css="#legacy"), "css", "#legacy"),
    ],
)
def test_each_ground_renders_the_selector_it_should(
    locator: Locator, strategy: str, selector: str
) -> None:
    assert locator.strategy == strategy
    assert locator.render(SYNTAX) == selector


def test_the_strongest_available_ground_wins() -> None:
    """A control offering everything is located by role and name."""
    rich = Locator(
        role="textbox",
        name="Search products",
        test_id="search-input",
        placeholder="Search products",
        dom_id="q",
        css="#q",
    )
    assert rich.strategy == "role_name"
    assert rich.render(SYNTAX) == 'role=textbox[name="Search products"]'


def test_a_quoted_name_is_escaped() -> None:
    assert Locator(role="button", name='Say "hi"').render(SYNTAX) == (
        'role=button[name="Say \\"hi\\""]'
    )


def test_a_quoted_placeholder_is_escaped() -> None:
    rendered = Locator(
        role="textbox", name="q", accessible_name=False, placeholder='Say "hi"'
    ).render(SYNTAX)
    assert rendered == '[placeholder="Say \\"hi\\""]'


# --- the refusals --------------------------------------------------------------------------


def test_a_control_with_no_usable_ground_gets_no_selector() -> None:
    """The refusal the whole ladder exists to make possible."""
    nothing = Locator(role="textbox", name="q", accessible_name=False)
    assert nothing.strategy == "none"
    assert nothing.render(SYNTAX) is None


def test_a_generically_named_control_is_not_located_by_name() -> None:
    """A `link` named "link" is what a recorder writes for an unnamed element."""
    generic = Locator(role="link", name="link")
    assert generic.strategy == "none"
    assert generic.render(SYNTAX) is None


def test_a_name_the_browser_would_not_compute_is_not_used_as_one() -> None:
    """`role=textbox[name="q"]` matches on the *accessible* name, which is not "q".

    The fallback keeps an unlabelled control describable. Rendering it as an
    accessible name produced a selector citing a real segment and resolving to
    zero elements.
    """
    fallback = Locator(role="textbox", name="q", accessible_name=False, test_id="search")
    assert fallback.render(SYNTAX) == "data-testid=search"


# --- indexing -----------------------------------------------------------------------------


def test_a_symbolic_identifier_resolves_through_a_recorded_test_id() -> None:
    index = EvidenceIndex.from_segments(
        [_segment([{"role": "button", "name": "Sign in", "test_id": "signin-btn"}])]
    )
    assert sorted(index.controls) == ["sign in", "signin btn"]
    assert index.controls["signin btn"].render(SYNTAX) == 'role=button[name="Sign in"]'


def test_a_symbolic_identifier_matching_nothing_recorded_resolves_to_nothing() -> None:
    index = EvidenceIndex.from_segments(
        [_segment([{"role": "button", "name": "Sign in", "test_id": "signin-btn"}])]
    )
    assert "shorts nav" not in index.controls


def test_a_recorded_link_is_addressable_without_having_been_clicked() -> None:
    index = EvidenceIndex.from_segments(
        [_segment([], links=[{"role": "link", "name": "Billing", "dom_id": "billing-nav"}])]
    )
    assert index.controls["billing"].render(SYNTAX) == 'role=link[name="Billing"]'
    assert "billing nav" in index.controls


def test_an_alias_never_merges_into_a_different_control() -> None:
    """Otherwise one locator claims one control's name and another's test id."""
    index = EvidenceIndex.from_segments(
        [
            _segment(
                [
                    {"role": "button", "name": "Search"},
                    {"role": "textbox", "name": "Query box", "test_id": "search"},
                ]
            )
        ]
    )
    search = index.controls["search"]
    assert (search.role, search.name) == ("button", "Search")
    assert search.test_id == "", "an alias leaked another control's test id"
    # The other control keeps its own identity under its own name.
    assert index.controls["query box"].test_id == "search"


def test_a_control_addressable_only_by_a_ground_nobody_names_is_still_kept() -> None:
    """It has a selector; it just has no global key a case could use.

    Indexing it under an invented name would be inventing a name, so it stays
    reachable only through the segment that recorded it.
    """
    segment = _segment(
        [{"role": "textbox", "name": "link", "accessible_name": False, "placeholder": "Go"}]
    )
    index = EvidenceIndex.from_segments([segment])
    assert index.controls_by_segment["seg_rec_0000"], "the control was dropped entirely"
    assert index.controls_by_segment["seg_rec_0000"][0].render(SYNTAX) == '[placeholder="Go"]'


def test_every_indexed_locator_from_a_recording_reads_as_observed() -> None:
    index = EvidenceIndex.from_segments(
        [_segment([{"role": "button", "name": "Sign in", "test_id": "signin-btn"}])]
    )
    for locator in index.controls.values():
        assert locator.observed
        assert locator.refs == ("seg_rec_0000",)
