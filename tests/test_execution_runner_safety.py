"""The vendored runner acts on the element the test named, or fails saying why.

Driven by a fake page object, so no browser is launched and no site is
contacted. What is pinned here is the v2 safety contract: v1 would, when the
requested target failed, retry against a generic submit button, a bare input,
a placeholder match or the Enter key, widen a failed element assertion to the
whole page's text, substitute `main, header, nav` for a missing selector, and
report a step it did not implement as passed. Each of those is a test below.

This is the behavioural half of the vendoring guarantee.
`tests/test_execution_integration.py` pins the copy in
`app/execution/runner/` byte-identical to its Phase 2 source; this module pins
what that copy *does*, which is what `EXECUTION_MODE=local` runs in-process and
what `app.execution.mapping` turns into the statuses the API reports. A
substituted element or a silently-passed step here would become a PASSED case
there, which is the one failure the mapping cannot detect.
"""

import pytest

from app.execution.runner.playwright_runner import (
    ASSERTION_FAILED,
    AUTOMATION_ERROR,
    ENVIRONMENT_ERROR,
    RUNNER_CONTRACT_VERSION,
    SUPPORTED_ACTIONS,
    SUPPORTED_EXPECTATIONS,
    StepFailure,
    resolve_unique,
    run_test_case,
)


class FakeLocator:
    """One selector's worth of page, with a recorded count."""

    def __init__(self, page, selector, count, text="", visible=True, raises=None):
        self.page = page
        self.selector = selector
        self._count = count
        self._text = text
        self._visible = visible
        self._raises = raises

    def count(self):
        return self._count

    def _maybe_raise(self, operation):
        self.page.calls.append((operation, self.selector))
        if self._raises is not None:
            raise self._raises

    def click(self, **_kwargs):
        self._maybe_raise("click")

    def fill(self, value, **_kwargs):
        self.page.filled.append((self.selector, value))
        self._maybe_raise("fill")

    def select_option(self, value, **_kwargs):
        self.page.selected.append((self.selector, value))
        self._maybe_raise("select_option")

    def hover(self, **_kwargs):
        self._maybe_raise("hover")

    def press(self, key, **_kwargs):
        self.page.pressed.append((self.selector, key))
        self._maybe_raise("press")

    def inner_text(self, **_kwargs):
        self._maybe_raise("inner_text")
        return self._text

    def is_visible(self, **_kwargs):
        self._maybe_raise("is_visible")
        return self._visible

    def scroll_into_view_if_needed(self, **_kwargs):
        pass


class FakePage:
    """A page whose contents the test declares outright.

    `elements` maps a selector to what resolving it finds. Anything not in the
    map resolves to zero elements, which is the honest answer for a selector
    naming something that is not there.
    """

    def __init__(self, elements=None, url="http://site.test/", title="Site", body=""):
        self.elements = elements or {}
        self.url = url
        self._title = title
        self.body = body
        self.calls = []
        self.filled = []
        self.selected = []
        self.pressed = []
        self.goto_urls = []
        self.keyboard = self
        self.waited_for = []
        self.evaluated = []
        self.goto_error = None

    # --- page API the runner uses ---
    def locator(self, selector):
        spec = self.elements.get(selector)
        if spec is None:
            return FakeLocator(self, selector, 0)
        return FakeLocator(
            self,
            selector,
            spec.get("count", 1),
            text=spec.get("text", ""),
            visible=spec.get("visible", True),
            raises=spec.get("raises"),
        )

    def goto(self, url, **_kwargs):
        self.goto_urls.append(url)
        if self.goto_error is not None:
            raise self.goto_error
        self.url = url

    def inner_text(self, selector):
        if selector == "body":
            return self.body
        return self.locator(selector).inner_text()

    def title(self):
        return self._title

    def content(self):  # pragma: no cover - present to prove it is not used
        raise AssertionError("the runner must not read raw HTML for a text assertion")

    def wait_for_load_state(self, *_args, **_kwargs):
        pass

    def wait_for_timeout(self, millis):
        self.waited_for.append(millis)

    def wait_for_selector(self, selector, **_kwargs):
        if self.elements.get(selector) is None:
            raise TimeoutError(f"no {selector}")
        self.waited_for.append(selector)

    def evaluate(self, script, *_args):
        # Records the script and evaluates to None, as `page.evaluate` does for
        # a statement with no value.
        self.evaluated.append(script)

    def press(self, key):  # keyboard.press
        self.pressed.append((None, key))

    def screenshot(self, **_kwargs):
        pass


def case(steps, expected=None, url="http://site.test/"):
    return {"id": "T-1", "name": "case", "url": url, "steps": steps, "expected": expected or []}


def run(page, test_case):
    return run_test_case(page, test_case)


# --- 1. unique resolution -----------------------------------------------------


def test_a_unique_selector_is_acted_on() -> None:
    page = FakePage({'role=button[name="Save"]': {"count": 1}})

    results, failure = run(
        page, case([{"action": "click", "selector": 'role=button[name="Save"]'}])
    )

    assert failure is None
    assert results[0]["status"] == "passed"
    assert ("click", 'role=button[name="Save"]') in page.calls


def test_a_missing_element_is_an_automation_error_not_a_substitution() -> None:
    """v1 clicked `button[type=submit]` or pressed Enter instead."""
    page = FakePage({'role=button[name="Other"]': {"count": 1}})

    results, failure = run(
        page, case([{"action": "click", "selector": 'role=button[name="Save"]'}])
    )

    assert failure["kind"] == AUTOMATION_ERROR
    assert failure["code"] == "locator_not_found"
    assert failure["selector"] == 'role=button[name="Save"]'
    assert results[0]["status"] == "failed"
    assert page.calls == [], "nothing else was clicked"
    assert page.evaluated == [], "no JavaScript click fallback"


def test_an_ambiguous_selector_is_refused_rather_than_taking_the_first() -> None:
    """v1 applied `.first` to every click and fill."""
    page = FakePage({"button.save": {"count": 3}})

    _, failure = run(page, case([{"action": "click", "selector": "button.save"}]))

    assert failure["kind"] == AUTOMATION_ERROR
    assert failure["code"] == "locator_ambiguous"
    assert failure["candidates"] == 3
    assert page.calls == []


@pytest.mark.parametrize(
    "selector",
    ['role=button[name="Submit order"]', "#login-button", "form .submit-btn"],
)
def test_a_selector_mentioning_submit_login_or_button_gets_no_keyword_fallback(selector) -> None:
    """The v1 fallback fired on exactly these words, whatever the real target."""
    page = FakePage({"button[type='submit'], input[type='submit'], form button": {"count": 1}})

    _, failure = run(page, case([{"action": "click", "selector": selector}]))

    assert failure["code"] == "locator_not_found"
    assert page.calls == []
    assert page.pressed == [], "no Enter key was pressed instead"


def test_resolve_unique_is_the_single_gate() -> None:
    page = FakePage({"#one": {"count": 1}, "#many": {"count": 2}})

    assert resolve_unique(page, "#one", "click").selector == "#one"
    for selector, code in (("#many", "locator_ambiguous"), ("#none", "locator_not_found")):
        with pytest.raises(StepFailure) as exc:
            resolve_unique(page, selector, "click")
        assert exc.value.code == code
    with pytest.raises(StepFailure) as exc:
        resolve_unique(page, "   ", "click")
    assert exc.value.code == "missing_target"


# --- 2. no substitute targets for a fill --------------------------------------


def test_a_fill_against_a_missing_field_does_not_type_anywhere_else() -> None:
    """v1 tried a bare `input`, then a placeholder, then `input[type=email]`."""
    page = FakePage({"input": {"count": 1}, "input[type='email']": {"count": 1}})

    _, failure = run(
        page,
        case([{"action": "fill", "selector": 'role=textbox[name="Email"]', "value": "a@b.test"}]),
    )

    assert failure["code"] == "locator_not_found"
    assert page.filled == [], "nothing was typed into another field"


def test_a_fill_with_no_value_is_reported() -> None:
    page = FakePage({'role=textbox[name="Email"]': {"count": 1}})

    _, failure = run(page, case([{"action": "fill", "selector": 'role=textbox[name="Email"]'}]))

    assert failure["code"] == "missing_value"
    assert page.filled == []


def test_a_fill_into_something_unfillable_is_an_incompatible_target() -> None:
    page = FakePage(
        {'role=link[name="News"]': {"count": 1, "raises": Exception("Element is not an <input>")}}
    )

    _, failure = run(
        page, case([{"action": "fill", "selector": 'role=link[name="News"]', "value": "x"}])
    )

    assert failure["kind"] == AUTOMATION_ERROR
    assert failure["code"] == "incompatible_target"


def test_a_successful_fill_records_the_value_once() -> None:
    page = FakePage({'role=textbox[name="Email"]': {"count": 1}})

    _, failure = run(
        page,
        case([{"action": "fill", "selector": 'role=textbox[name="Email"]', "value": "a@b.test"}]),
    )

    assert failure is None
    assert page.filled == [('role=textbox[name="Email"]', "a@b.test")]


# --- 3. assertions are not widened -------------------------------------------


def test_an_element_assertion_is_not_widened_to_the_page() -> None:
    """v1 fell back to `document.body.innerText`, then to raw HTML."""
    page = FakePage({"#total": {"count": 1, "text": "0.00"}}, body="Total: 99.00")

    _, failure = run(page, case([{"action": "assert", "selector": "#total", "value": "99.00"}]))

    assert failure["kind"] == ASSERTION_FAILED
    assert "#total" in failure["detail"]


def test_an_element_assertion_against_a_missing_element_is_an_automation_error() -> None:
    page = FakePage({}, body="Welcome back")

    _, failure = run(
        page, case([{"action": "assert", "selector": "#greeting", "value": "Welcome"}])
    )

    assert failure["kind"] == AUTOMATION_ERROR
    assert failure["code"] == "locator_not_found"


def test_a_page_scoped_text_assertion_still_works_without_a_selector() -> None:
    """The legitimate capability: no selector means the claim is about the page."""
    page = FakePage({}, body="Order placed")

    _, failure = run(page, case([{"action": "assert", "value": "Order placed"}]))

    assert failure is None


def test_element_visible_without_a_selector_invents_no_target() -> None:
    """v1 substituted `main, [role=main], header, nav, form, #root, #__next`."""
    page = FakePage({"main, [role='main'], header, nav, form, #root, #__next": {"count": 1}})

    _, failure = run(page, case([], expected=[{"type": "element_visible", "value": "Save"}]))

    assert failure["kind"] == AUTOMATION_ERROR
    assert failure["code"] == "missing_target"
    assert page.calls == []


def test_element_visible_checks_the_element_it_names() -> None:
    page = FakePage({"#banner": {"count": 1, "visible": False}})

    _, failure = run(
        page,
        case([], expected=[{"type": "element_visible", "value": "Banner", "selector": "#banner"}]),
    )

    assert failure["kind"] == ASSERTION_FAILED
    assert failure["selector"] == "#banner"


def test_element_not_visible_passes_when_the_element_is_absent() -> None:
    page = FakePage({})

    _, failure = run(
        page,
        case([], expected=[{"type": "element_not_visible", "value": "x", "selector": "#gone"}]),
    )

    assert failure is None, "absent is not visible"


def test_a_text_assertion_never_reads_raw_html() -> None:
    """`FakePage.content` raises, so a fallback to HTML would be visible here."""
    page = FakePage({}, body="Visible text only")

    _, failure = run(page, case([], expected=[{"type": "text_contains", "value": "Visible"}]))

    assert failure is None


# --- 4. nothing unimplemented is reported as passed ---------------------------


def test_an_unknown_action_is_unsupported_not_passed() -> None:
    """v1 fell through every branch and appended `status: passed`."""
    page = FakePage({})

    results, failure = run(page, case([{"action": "drag", "selector": "#a"}]))

    assert failure["code"] == "unsupported_action"
    assert results[0]["status"] == "failed"


def test_an_unknown_assertion_type_is_unsupported_not_passed() -> None:
    page = FakePage({})

    results, failure = run(page, case([], expected=[{"type": "pixel_perfect", "value": "x"}]))

    assert failure["code"] == "unsupported_assertion"
    assert results[0]["status"] == "failed"


def test_an_invalid_selector_is_reported_rather_than_swallowed() -> None:
    class Exploding(FakePage):
        def locator(self, selector):
            raise ValueError(f"bad selector {selector}")

    _, failure = run(Exploding(), case([{"action": "click", "selector": ">>>"}]))

    assert failure["code"] == "selector_invalid"


# --- 5. the rest of the vocabulary, still working ----------------------------


def test_navigation_failure_is_an_environment_error() -> None:
    page = FakePage({})
    page.goto_error = Exception("net::ERR_CONNECTION_REFUSED")

    _, failure = run(page, case([{"action": "navigate", "value": "http://site.test/"}]))

    assert failure["kind"] == ENVIRONMENT_ERROR
    assert failure["code"] == "navigation_failed"


def test_navigation_normalises_a_bare_host() -> None:
    page = FakePage({})

    _, failure = run(page, case([{"action": "goto", "value": "site.test/app"}]))

    assert failure is None
    assert page.goto_urls == ["https://site.test/app"]


def test_select_hover_and_press_require_their_target_and_value() -> None:
    page = FakePage({"#dropdown": {"count": 1}, "#menu": {"count": 1}})

    _, no_option = run(page, case([{"action": "select", "selector": "#dropdown"}]))
    assert no_option["code"] == "missing_value"

    _, no_target = run(page, case([{"action": "hover"}]))
    assert no_target["code"] == "missing_target"

    _, no_key = run(page, case([{"action": "press", "selector": "#menu"}]))
    assert no_key["code"] == "missing_value"

    _, ok = run(page, case([{"action": "select", "selector": "#dropdown", "value": "UK"}]))
    assert ok is None
    assert page.selected == [("#dropdown", "UK")]


def test_a_wait_without_a_duration_or_a_selector_is_reported() -> None:
    page = FakePage({})

    _, failure = run(page, case([{"action": "wait"}]))

    assert failure["code"] == "missing_value"


def test_a_wait_for_a_missing_selector_times_out_as_an_automation_error() -> None:
    page = FakePage({})

    _, failure = run(page, case([{"action": "wait", "input": {"selector": "#late"}}]))

    assert failure["code"] == "wait_timeout"


def test_the_nested_input_shape_is_still_accepted() -> None:
    """`normalize_test_case` emits this shape, so it has to keep working."""
    page = FakePage({"#email": {"count": 1}})

    _, failure = run(
        page, case([{"action": "fill", "input": {"selector": "#email", "value": "a@b.test"}}])
    )

    assert failure is None
    assert page.filled == [("#email", "a@b.test")]


def test_steps_run_in_order_and_stop_at_the_first_failure() -> None:
    page = FakePage({"#one": {"count": 1}, "#three": {"count": 1}})

    results, failure = run(
        page,
        case(
            [
                {"action": "click", "selector": "#one"},
                {"action": "click", "selector": "#two"},
                {"action": "click", "selector": "#three"},
            ]
        ),
    )

    assert [r["status"] for r in results] == ["passed", "failed"]
    assert failure["step"] == 2
    assert page.calls == [("click", "#one")], "the third step never ran"


def test_a_passing_case_reports_every_step_and_assertion() -> None:
    page = FakePage({'role=link[name="Cart"]': {"count": 1}}, url="http://site.test/")

    results, failure = run(
        page,
        {
            "id": "QA-009",
            "name": "cart",
            "url": "http://site.test/",
            "steps": [
                {"action": "goto", "value": "http://site.test/cart.html"},
                {"action": "click", "selector": 'role=link[name="Cart"]'},
            ],
            "expected": [{"type": "url_contains", "value": "cart.html"}],
        },
    )

    assert failure is None
    assert [r["status"] for r in results] == ["passed", "passed", "passed"]
    assert results[-1]["step"] == "Expected 1"


# --- 6. the published contract ------------------------------------------------


def test_the_vocabularies_are_exported_for_an_integrating_backend() -> None:
    assert RUNNER_CONTRACT_VERSION == 2
    for action in ("goto", "click", "fill", "select", "press", "hover", "scroll", "wait", "assert"):
        assert action in SUPPORTED_ACTIONS
    for expectation in (
        "url_contains",
        "url_not_contains",
        "title_contains",
        "element_visible",
        "element_not_visible",
        "text_contains",
        "not_text_contains",
        "no_dialog",
    ):
        assert expectation in SUPPORTED_EXPECTATIONS


def test_every_failure_carries_a_kind_and_a_code() -> None:
    page = FakePage({"#many": {"count": 2}})

    for steps, expected in (
        ([{"action": "click", "selector": "#missing"}], None),
        ([{"action": "click", "selector": "#many"}], None),
        ([{"action": "nope"}], None),
        ([], [{"type": "element_visible", "value": "x"}]),
    ):
        _, failure = run(page, case(steps, expected=expected))
        assert failure["kind"] in {ASSERTION_FAILED, AUTOMATION_ERROR, ENVIRONMENT_ERROR}
        assert failure["code"]
        assert failure["detail"]
        assert "step" in failure
