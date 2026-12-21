"""The recorded name of a control is the one a test can locate it by.

A capture identifies every control by ARIA role and accessible name, and the
whole point of doing so is that a generated `role=button[name="Save"]` finds
that control again later. That only holds if the name the recorder writes is
the name the *browser* computes. Reading `element.textContent` instead is not a
near-enough approximation - it produces names that resolve to nothing:

* it reads `aria-hidden` subtrees the computation skips, so a page that shows a
  label and repeats it for screen readers was recorded as `HomesHomes`,
  `PricePrice filter`, `Type of placeType of place filter`;
* it runs block-level children together with no separator, where the
  computation inserts one, so `Guests` above `Add guests` was recorded as
  `GuestsAdd guests` rather than `Guests Add guests`.

Four of the nine locator failures in the Airbnb execution run
`2193343b-225e-4c23-9840-1bea9044afee` were exactly this: a name read off the
page, carried faithfully through reconstruction and conversion, and matched by
nothing. The duplication is not removed downstream - no stage may rewrite an
accessible name, because `PricePrice filter` and `Price filter` are not
distinguishable from a name a page really has. It is not produced in the first
place.

**Two kinds of test, and the second is the one that cannot drift.**

1. Source guards, which run anywhere: the injected scripts name controls
   through `accessibleName` and never through an element's text.
2. A browser check against `tests/fixtures/accessible_names/controls.html`, a
   local file with no network of any kind. Each control there declares, in
   `data-accname`, the name the browser computes, and the test asserts three
   things at once: the fixture's declared name is what Chromium really computes
   (so the fixture cannot rot), `accessibleName` agrees with it, and the
   recorded `(role, name)` pair resolves through Playwright's role engine to
   exactly one element - the same engine `app/execution/runner` resolves a
   selector with. The browser tests skip where Playwright or its browser is
   absent, which is most CI.
"""

import re
from pathlib import Path

import pytest

from app.walkthrough import recorder as recorder_module

FIXTURE = Path(__file__).parent / "fixtures" / "accessible_names" / "controls.html"
FIXTURE_URL = FIXTURE.resolve().as_uri()

#: The names the broken computation produced, taken from the Airbnb capture
#: (`seg_e5bf35_0003`, `_0028`, `_0032`, `_0057`) and the flow approved from it.
RECORDED_BEFORE_THE_FIX = {
    "HomesHomes": "Homes",
    "PricePrice filter": "Price filter",
    "Type of placeType of place filter": "Type of place filter",
    "GuestsAdd guests": "Guests Add guests",
}


# --- 1. source guards, no browser ---------------------------------------------


def test_both_injected_scripts_share_one_name_computation() -> None:
    """One function, so a click and a screen description cannot disagree."""
    shared = recorder_module._ACCESSIBLE_NAME_SCRIPT

    assert "const accessibleName = (el) =>" in shared
    assert shared in recorder_module._OBSERVER_SCRIPT
    assert shared in recorder_module._SCREEN_SCRIPT


def test_the_name_computation_skips_aria_hidden_and_separates_blocks() -> None:
    """The two rules whose absence produced the unmatchable names."""
    shared = recorder_module._ACCESSIBLE_NAME_SCRIPT

    assert "el.getAttribute('aria-hidden') === 'true'" in shared
    assert "nameSeparated" in shared
    assert "display !== 'inline' && display !== 'contents'" in shared


def test_no_control_is_named_by_its_text_content() -> None:
    """`textContent` is what this replaces; a fallback to it would restore it."""
    for script in (recorder_module._OBSERVER_SCRIPT, recorder_module._SCREEN_SCRIPT):
        assert "name = clean(el.textContent)" not in script
        assert "const text = (el.textContent || '').trim();" not in script


def test_a_form_is_still_named_by_itself_rather_than_by_its_labels() -> None:
    """The existing rule, which the subtree walk must not undo.

    A form's content is every label inside it, which is how one real capture
    named a form "checkbox 1 checkbox 2".
    """
    script = recorder_module._OBSERVER_SCRIPT

    assert "if ((el.tagName || '').toLowerCase() === 'form') {" in script
    assert "? formName.trim() : 'form'" in script


# --- 2. against the browser, on a local fixture --------------------------------


def _page(playwright):
    browser = playwright.chromium.launch()
    page = browser.new_page()
    page.goto(FIXTURE_URL)
    return browser, page


@pytest.fixture(scope="module")
def browser_page():
    """A Chromium on the local fixture, or a skip where there is none."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:  # pragma: no cover - playwright is optional
        pytest.skip("playwright is not installed")

    with sync_playwright() as playwright:
        try:
            browser, page = _page(playwright)
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - no browser
            pytest.skip(f"no Chromium is available: {exc}")
        try:
            yield page
        finally:
            browser.close()


def _declared(page) -> list[tuple[str, str]]:
    """`(id, data-accname)` for every control the fixture declares a name for."""
    return page.eval_on_selector_all(
        "[data-accname]",
        "els => els.map(e => [e.id, e.getAttribute('data-accname')])",
    )


def test_the_fixture_declares_the_names_chromium_actually_computes(browser_page) -> None:
    """The fixture cannot rot into asserting its own mistake.

    `aria_snapshot` is Playwright's own rendering of the accessibility tree, so
    a declared name that Chromium does not compute fails here rather than
    quietly becoming the thing `accessibleName` is measured against.
    """
    snapshot = browser_page.locator("body").aria_snapshot()

    for element_id, declared in _declared(browser_page):
        assert f'"{declared}"' in snapshot, (
            f"#{element_id} declares {declared!r}, which is not in the "
            f"accessibility tree Chromium reports:\n{snapshot}"
        )


def test_the_recorder_computes_the_name_the_browser_computes(browser_page) -> None:
    """Every naming rule in the fixture, through the recorder's own source."""
    probe = (
        "(() => {"
        + recorder_module._ACCESSIBLE_NAME_SCRIPT
        + " return Array.from(document.querySelectorAll('[data-accname]'))"
        + "   .map(e => [e.id, e.getAttribute('data-accname'), accessibleName(e)]); })()"
    )

    wrong = [
        (element_id, declared, computed)
        for element_id, declared, computed in browser_page.evaluate(probe)
        if declared != computed
    ]

    assert not wrong, "\n".join(
        f"#{i}: the browser computes {d!r}, the recorder computed {c!r}" for i, d, c in wrong
    )


def test_the_airbnb_patterns_no_longer_produce_an_unmatchable_name(browser_page) -> None:
    """The four names from the failed run, each now the one the page really has."""
    probe = (
        "(() => {"
        + recorder_module._ACCESSIBLE_NAME_SCRIPT
        + " return Array.from(document.querySelectorAll('[data-accname]'))"
        + "   .map(e => accessibleName(e)); })()"
    )
    computed = set(browser_page.evaluate(probe))

    for broken, correct in RECORDED_BEFORE_THE_FIX.items():
        assert broken not in computed, f"{broken!r} is a name no locator can match"
        if correct in {declared for _, declared in _declared(browser_page)}:
            assert correct in computed


def test_a_legitimately_repeated_word_survives_untouched(browser_page) -> None:
    """The other half of the fix, and the one a careless version would break.

    `Bora Bora` and `New York, New York` really are the names those controls
    have, and `Open in YouTube Music` is one word with an inner capital rather
    than two labels run together. The recorder computes the browser's name and
    nothing rewrites it, so all three come through exactly — a stage that
    de-duplicated repeated text to "fix" `HomesHomes` would mangle every one of
    them.
    """
    probe = (
        "(() => {"
        + recorder_module._ACCESSIBLE_NAME_SCRIPT
        + " return Array.from(document.querySelectorAll('[data-accname]'))"
        + "   .map(e => [e.id, accessibleName(e)]); })()"
    )
    computed = dict(browser_page.evaluate(probe))

    assert computed["bora"] == "Bora Bora"
    assert computed["new-york"] == "New York, New York"
    assert computed["ytm"] == "Open in YouTube Music"

    # And the diagnosis layer must not call any of them malformed, which is
    # what would send someone to re-record a correct capture.
    from app.execution.diagnosis import malformed_name

    for element_id in ("bora", "new-york", "ytm"):
        assert malformed_name(computed[element_id]) == "", computed[element_id]


def test_every_described_control_resolves_to_exactly_one_element(browser_page) -> None:
    """The invariant the capture exists to provide.

    A described control is addressable: the `(role, name)` the recorder writes,
    spelled the way `app.testgen.phase2` spells it and resolved by the engine
    `app.execution.runner` resolves with, finds that one control. Before the
    fix four of the fixture's controls resolved to zero elements.
    """
    described = browser_page.evaluate(recorder_module._SCREEN_SCRIPT)

    for control in described["controls"]:
        name = control["name"].replace('"', '\\"')
        selector = f'role={control["role"]}[name="{name}"]'
        assert browser_page.locator(selector).count() == 1, (
            f"the capture describes {control['name']!r} as a {control['role']}, "
            f"and {selector} resolves to "
            f"{browser_page.locator(selector).count()} elements"
        )


def test_a_clicked_target_is_named_the_same_way_as_a_described_one(browser_page) -> None:
    """The observer's `nameOf` and the screen description must not diverge.

    They are separate code paths over the same page, and an action recorded
    under a different name than the screen described would make a case target
    a control the screen does not list.
    """
    name_of = re.search(
        r"const nameOf = \(el\) => \{.*?\n  \};", recorder_module._OBSERVER_SCRIPT, re.DOTALL
    )
    assert name_of is not None, "the observer's nameOf could not be read"

    probe = (
        "(() => {"
        + recorder_module._ACCESSIBLE_NAME_SCRIPT
        + name_of.group(0)
        + " return Array.from(document.querySelectorAll('[data-accname]'))"
        + "   .map(e => [e.getAttribute('data-accname'), nameOf(e)]); })()"
    )

    for declared, reported in browser_page.evaluate(probe):
        assert declared == reported
