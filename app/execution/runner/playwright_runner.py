"""Playwright runner for structured test cases.

Executes a test case step by step and returns a structured result with
screenshots and network logs as evidence.

SAFETY CONTRACT (v2)
--------------------
A step acts on the element the test case named, or it fails. The runner never
substitutes a different element, and it never reports success for something it
did not do. Concretely:

* a selector must resolve to exactly ONE element. Zero is `locator_not_found`,
  more than one is `locator_ambiguous`. `.first` is not applied on the runner's
  own initiative, because "the first of several" is a different element from
  "the one the test named".
* there are no substitute targets. A failed click is not retried against
  `button[type=submit]`, `form button` or the Enter key; a failed fill is not
  retried against a bare `input`, a placeholder match or `input[type=email]`;
  a missing selector is not replaced by `body`, `select`, `main` or any other
  stand-in.
* an element-scoped assertion is checked against that element only. It is
  never widened to the page's text or HTML, because "the page contains the
  word" is a weaker claim than the test made.
* an unknown action or assertion type is reported as unsupported. Silently
  passing a step the runner does not implement is the worst possible answer.
* a selector error is never swallowed. Every failure carries a kind and a code
  so a caller can tell an application defect from an automation problem.

Behaviour changes from v1 are listed in `CONTRACT_CHANGES`, which exists so an
integrating backend can diff vocabularies rather than read prose.

Legitimate capabilities are unchanged: the action and assertion vocabularies,
the navigation retry on a transient network error, per-step screenshots,
network logging, dialog capture and the evidence directory layout.
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from playwright.sync_api import Request, Response, sync_playwright

#: Bumped when the request or result contract changes. v1 had no version key.
RUNNER_CONTRACT_VERSION = 2

CONTRACT_CHANGES = (
    "v2: a selector must resolve to exactly one element; no substitute targets "
    "for a failed click, fill, select, hover, press or wait; element-scoped "
    "assertions are not widened to the page; a missing selector is never "
    "replaced; unknown actions and assertion types are reported as unsupported "
    "instead of passing; every failure carries failure.kind and failure.code.",
)

# --- failure vocabulary -------------------------------------------------------
#
# `kind` answers "whose problem is this?" and `code` answers "what exactly?".
# A caller maps the kind onto its own status vocabulary and uses the code for
# diagnostics, so both are stable strings rather than prose.

ASSERTION_FAILED = "assertion_failed"
AUTOMATION_ERROR = "automation_error"
ENVIRONMENT_ERROR = "environment_error"

FAILURE_KINDS = (ASSERTION_FAILED, AUTOMATION_ERROR, ENVIRONMENT_ERROR)

FAILURE_CODES = (
    "assertion_failed",
    "dialog_unexpected",
    "incompatible_target",
    "locator_ambiguous",
    "locator_not_found",
    "missing_target",
    "missing_value",
    "navigation_failed",
    "selector_invalid",
    "unsupported_action",
    "unsupported_assertion",
    "wait_timeout",
)

# --- action and assertion vocabularies ---------------------------------------
#
# Module constants rather than inline literals so an integrating backend can
# import them and detect drift instead of parsing this file.

NAVIGATE_ACTIONS = ["navigate", "goto", "open", "url"]
FILL_ACTIONS = ["fill", "type", "input", "write", "enter"]
CLICK_ACTIONS = ["click", "press_button", "tap", "submit"]
WAIT_ACTIONS = ["wait", "wait_for", "delay", "sleep"]
ASSERT_ACTIONS = ["assert", "verify", "expect", "check_text"]
SELECT_ACTIONS = ["select", "choose"]
PRESS_ACTIONS = ["press", "keypress", "keydown"]
HOVER_ACTIONS = ["hover"]
SCROLL_ACTIONS = ["scroll"]

SUPPORTED_ACTIONS = (
    NAVIGATE_ACTIONS
    + FILL_ACTIONS
    + CLICK_ACTIONS
    + WAIT_ACTIONS
    + ASSERT_ACTIONS
    + SELECT_ACTIONS
    + PRESS_ACTIONS
    + HOVER_ACTIONS
    + SCROLL_ACTIONS
)

URL_CONTAINS = ["url_contains"]
URL_NOT_CONTAINS = ["url_not_contains"]
URL_MATCHES = ["url_matches", "url_match"]
TITLE_CONTAINS = ["title_contains", "page_title_contains"]
ELEMENT_VISIBLE = ["element_visible", "visible", "assert_visible"]
ELEMENT_NOT_VISIBLE = ["element_not_visible", "not_visible"]
TEXT_CONTAINS = ["text_contains", "contains_text"]
NOT_TEXT_CONTAINS = ["not_text_contains", "not_contains_text"]
NO_DIALOG = ["no_dialog"]

SUPPORTED_EXPECTATIONS = (
    URL_CONTAINS
    + URL_NOT_CONTAINS
    + URL_MATCHES
    + TITLE_CONTAINS
    + ELEMENT_VISIBLE
    + ELEMENT_NOT_VISIBLE
    + TEXT_CONTAINS
    + NOT_TEXT_CONTAINS
    + NO_DIALOG
)

#: Playwright messages that mean "this element cannot carry that operation",
#: as opposed to "this element is not here".
_INCOMPATIBLE_HINTS = (
    "not an <input>",
    "not an <select>",
    "not a <select>",
    "not an input",
    "cannot type",
    "element is not an",
    "did not find some options",
    "not a checkbox",
)

#: Transient browser-side network failures worth one retry during navigation.
_TRANSIENT_NAVIGATION = (
    "ERR_NETWORK_CHANGED",
    "ERR_CONNECTION_RESET",
    "ERR_NAME_NOT_RESOLVED",
)

DEFAULT_ACTION_TIMEOUT_MS = 6000
DEFAULT_NAVIGATION_TIMEOUT_MS = 30000
DEFAULT_WAIT_TIMEOUT_MS = 8000

#: Environment variable naming where evidence is written.
#:
#: The default is unchanged — `backend-execution/evidence`, beside this file —
#: so the service behaves exactly as before. It is overridable because this
#: module is also imported in-process by an integrating backend, where "beside
#: the runner" is inside that backend's source tree. The integrator points this
#: at its own artifacts directory rather than forking the runner.
EVIDENCE_DIR_ENV = "EXECUTION_EVIDENCE_DIR"


def evidence_root(explicit: Optional[str] = None) -> str:
    """Where this runner writes screenshots and network logs.

    `explicit` (an in-process caller's own directory) wins over the
    environment, so an integrating backend need not change `os.environ`.
    """
    override = (explicit or os.environ.get(EVIDENCE_DIR_ENV) or "").strip()
    if override:
        return os.path.abspath(override)
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "evidence"))


class StepFailure(Exception):
    """A step did not do what the test case asked, with the reason classified."""

    def __init__(
        self,
        kind: str,
        code: str,
        detail: str,
        selector: Optional[str] = None,
        candidates: Optional[int] = None,
    ):
        super().__init__(detail)
        self.kind = kind
        self.code = code
        self.detail = detail
        self.selector = selector
        self.candidates = candidates

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "kind": self.kind,
            "code": self.code,
            "detail": self.detail,
        }
        if self.selector is not None:
            payload["selector"] = self.selector
        if self.candidates is not None:
            payload["candidates"] = self.candidates
        return payload


def normalize_url(url: str) -> str:
    """Ensures any URL string has a valid http:// or https:// scheme."""
    if not url:
        raise ValueError("Target URL is required for navigation")
    url_str = url.strip()
    if not url_str.startswith(("http://", "https://", "about:", "data:", "file://")):
        if "localhost" in url_str or "127.0.0.1" in url_str:
            return f"http://{url_str}"
        return f"https://{url_str}"
    return url_str


def _classify_action_error(exc: Exception, selector: Optional[str]) -> StepFailure:
    """A Playwright error turned into a failure a caller can act on."""
    message = str(exc)
    lowered = message.lower()
    if any(hint in lowered for hint in _INCOMPATIBLE_HINTS):
        return StepFailure(
            AUTOMATION_ERROR,
            "incompatible_target",
            f"the element '{selector}' cannot carry this operation: {message}",
            selector=selector,
        )
    return StepFailure(
        AUTOMATION_ERROR,
        "locator_not_found",
        f"the element '{selector}' did not accept this operation: {message}",
        selector=selector,
    )


def resolve_unique(page: Any, selector: Optional[str], action: str) -> Any:
    """The one element `selector` names, or a structured failure.

    Exactly one. Zero means the test named something that is not on the page;
    more than one means the test named something the page answers twice, and
    picking either would be acting on an element the test did not identify.
    """
    cleaned = (selector or "").strip()
    if not cleaned:
        raise StepFailure(
            AUTOMATION_ERROR,
            "missing_target",
            f"the '{action}' step names no selector, and no target is substituted for it",
        )

    try:
        locator = page.locator(cleaned)
        count = locator.count()
    except Exception as exc:
        raise StepFailure(
            AUTOMATION_ERROR,
            "selector_invalid",
            f"the selector '{cleaned}' could not be evaluated: {exc}",
            selector=cleaned,
        ) from exc

    if count == 0:
        raise StepFailure(
            AUTOMATION_ERROR,
            "locator_not_found",
            f"no element matches '{cleaned}' on this page",
            selector=cleaned,
        )
    if count > 1:
        raise StepFailure(
            AUTOMATION_ERROR,
            "locator_ambiguous",
            (
                f"{count} elements match '{cleaned}', so which one the step means "
                "is not determined. The selector must identify one element."
            ),
            selector=cleaned,
            candidates=count,
        )
    return locator


def element_text(page: Any, selector: str, action: str) -> str:
    """The text of the one element `selector` names. Never the page's text."""
    locator = resolve_unique(page, selector, action)
    try:
        return str(locator.inner_text(timeout=DEFAULT_ACTION_TIMEOUT_MS) or "")
    except Exception as exc:
        raise _classify_action_error(exc, selector) from exc


def page_text(page: Any) -> str:
    """The rendered text of the whole page, for a page-scoped assertion.

    Rendered text rather than `page.content()`: HTML would match a word in an
    attribute or a comment, which is not what "the page shows this" means.
    """
    try:
        return str(page.inner_text("body") or "")
    except Exception:
        return ""


def _step_fields(step: Dict[str, Any]) -> Tuple[str, Optional[str], Any]:
    """`(action, selector, value)` from either a flat step or a nested `input`."""
    action_raw = str(step.get("action", "")).strip().lower()
    raw_input = step.get("input")
    input_dict = raw_input if isinstance(raw_input, dict) else {}

    selector_source = (
        step.get("selector")
        or step.get("target")
        or input_dict.get("selector")
        or input_dict.get("target")
        or (raw_input if isinstance(raw_input, str) and not step.get("value") else "")
    )
    selector = str(selector_source).strip() or None

    for candidate in (
        step.get("value"),
        step.get("text"),
        input_dict.get("value"),
        input_dict.get("text"),
        None if isinstance(raw_input, dict) else raw_input,
    ):
        if candidate is not None:
            return action_raw, selector, candidate
    return action_raw, selector, None


def _perform_step(
    page: Any,
    action: str,
    selector: Optional[str],
    value: Any,
    step: Dict[str, Any],
    test_case: Dict[str, Any],
    dialog_logs: List[str],
) -> None:
    """One step, against the element it named. Raises `StepFailure` on any issue."""
    raw_input = step.get("input")
    input_dict = raw_input if isinstance(raw_input, dict) else {}

    if action in NAVIGATE_ACTIONS:
        target = str(value or selector or test_case.get("url") or "").strip()
        try:
            target = normalize_url(target)
        except ValueError as exc:
            raise StepFailure(AUTOMATION_ERROR, "missing_target", str(exc)) from exc
        try:
            page.goto(target, wait_until="domcontentloaded", timeout=DEFAULT_NAVIGATION_TIMEOUT_MS)
        except Exception as first_error:
            if not any(code in str(first_error) for code in _TRANSIENT_NAVIGATION):
                raise StepFailure(
                    ENVIRONMENT_ERROR,
                    "navigation_failed",
                    f"navigation to '{target}' failed: {first_error}",
                ) from first_error
            time.sleep(1.5)
            try:
                page.goto(
                    target, wait_until="domcontentloaded", timeout=DEFAULT_NAVIGATION_TIMEOUT_MS
                )
            except Exception as retry_error:
                raise StepFailure(
                    ENVIRONMENT_ERROR,
                    "navigation_failed",
                    f"navigation to '{target}' failed twice: {retry_error}",
                ) from retry_error
        try:
            page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            # Settling is best-effort: the navigation itself succeeded.
            pass

    elif action in FILL_ACTIONS:
        if value is None:
            raise StepFailure(
                AUTOMATION_ERROR,
                "missing_value",
                f"the '{action}' step supplies no value to enter",
                selector=selector,
            )
        locator = resolve_unique(page, selector, action)
        try:
            locator.fill(str(value), timeout=DEFAULT_ACTION_TIMEOUT_MS)
        except Exception as exc:
            raise _classify_action_error(exc, selector) from exc

    elif action in CLICK_ACTIONS:
        locator = resolve_unique(page, selector, action)
        try:
            locator.scroll_into_view_if_needed(timeout=2000)
        except Exception:
            # Scrolling is an aid, not the operation; the click decides.
            pass
        try:
            locator.click(timeout=DEFAULT_ACTION_TIMEOUT_MS)
        except Exception as exc:
            raise _classify_action_error(exc, selector) from exc

    elif action in WAIT_ACTIONS:
        waited = False
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            page.wait_for_timeout(int(value) if int(value) > 100 else int(value) * 1000)
            waited = True
        elif isinstance(value, str) and value.strip().isdigit():
            millis = int(value.strip())
            page.wait_for_timeout(millis if millis > 100 else millis * 1000)
            waited = True
        elif isinstance(input_dict.get("wait_ms"), (int, float)):
            page.wait_for_timeout(int(input_dict["wait_ms"]))
            waited = True
        elif selector:
            try:
                page.wait_for_selector(selector, timeout=DEFAULT_WAIT_TIMEOUT_MS)
            except Exception as exc:
                raise StepFailure(
                    AUTOMATION_ERROR,
                    "wait_timeout",
                    f"waiting for '{selector}' timed out: {exc}",
                    selector=selector,
                ) from exc
            waited = True
        if not waited:
            raise StepFailure(
                AUTOMATION_ERROR,
                "missing_value",
                f"the '{action}' step names neither a duration nor a selector to wait for",
            )

    elif action in ASSERT_ACTIONS:
        expected_text = value
        if expected_text is None:
            expected_text = input_dict.get("expected_text")
        if expected_text is None:
            expected_text = input_dict.get("text")
        expected_text = "" if expected_text is None else str(expected_text)

        if selector:
            if expected_text:
                actual = element_text(page, selector, action)
                if expected_text.lower() not in actual.lower():
                    raise StepFailure(
                        ASSERTION_FAILED,
                        "assertion_failed",
                        (
                            f"expected '{expected_text}' in the text of '{selector}', "
                            f"which reads '{actual[:200]}'"
                        ),
                        selector=selector,
                    )
            else:
                locator = resolve_unique(page, selector, action)
                try:
                    visible = bool(locator.is_visible(timeout=DEFAULT_ACTION_TIMEOUT_MS))
                except Exception as exc:
                    raise _classify_action_error(exc, selector) from exc
                if not visible:
                    raise StepFailure(
                        ASSERTION_FAILED,
                        "assertion_failed",
                        f"the element '{selector}' is not visible",
                        selector=selector,
                    )
        elif expected_text:
            # No selector: the step makes a claim about the page, and a
            # page-scoped check is what it asked for.
            if expected_text.lower() not in page_text(page).lower():
                raise StepFailure(
                    ASSERTION_FAILED,
                    "assertion_failed",
                    f"the text '{expected_text}' is not on the page",
                )
        else:
            raise StepFailure(
                AUTOMATION_ERROR,
                "missing_target",
                f"the '{action}' step names neither an element nor a text to check",
            )

    elif action in SELECT_ACTIONS:
        if value is None or str(value) == "":
            raise StepFailure(
                AUTOMATION_ERROR,
                "missing_value",
                f"the '{action}' step names no option to choose",
                selector=selector,
            )
        locator = resolve_unique(page, selector, action)
        try:
            locator.select_option(str(value), timeout=DEFAULT_ACTION_TIMEOUT_MS)
        except Exception as exc:
            raise _classify_action_error(exc, selector) from exc

    elif action in PRESS_ACTIONS:
        if value is None or str(value).strip() == "":
            raise StepFailure(
                AUTOMATION_ERROR,
                "missing_value",
                f"the '{action}' step names no key to press",
                selector=selector,
            )
        key = str(value).strip()
        if selector:
            locator = resolve_unique(page, selector, action)
            try:
                locator.press(key, timeout=DEFAULT_ACTION_TIMEOUT_MS)
            except Exception as exc:
                raise _classify_action_error(exc, selector) from exc
        else:
            page.keyboard.press(key)

    elif action in HOVER_ACTIONS:
        locator = resolve_unique(page, selector, action)
        try:
            locator.hover(timeout=DEFAULT_ACTION_TIMEOUT_MS)
        except Exception as exc:
            raise _classify_action_error(exc, selector) from exc

    elif action in SCROLL_ACTIONS:
        page.evaluate("window.scrollBy(0, 500)")

    else:
        raise StepFailure(
            AUTOMATION_ERROR,
            "unsupported_action",
            (
                f"'{action}' is not an action this runner performs. Supported: "
                f"{', '.join(sorted(set(SUPPORTED_ACTIONS)))}."
            ),
        )


def _evaluate_expectation(page: Any, expectation: Dict[str, Any], dialog_logs: List[str]) -> None:
    """One root-level assertion. Raises `StepFailure` when it does not hold."""
    exp_type = str(expectation.get("type", "")).strip().lower()
    exp_value = str(expectation.get("value", ""))
    raw_selector = expectation.get("selector")
    exp_selector = str(raw_selector).strip() if isinstance(raw_selector, str) else None
    exp_selector = exp_selector or None

    if exp_type in URL_CONTAINS:
        current = page.url
        if exp_value.lower() not in str(current).lower():
            raise StepFailure(
                ASSERTION_FAILED,
                "assertion_failed",
                f"expected the URL to contain '{exp_value}', but it is '{current}'",
            )

    elif exp_type in URL_NOT_CONTAINS:
        current = page.url
        if exp_value.lower() in str(current).lower():
            raise StepFailure(
                ASSERTION_FAILED,
                "assertion_failed",
                f"expected the URL not to contain '{exp_value}', but it is '{current}'",
            )

    elif exp_type in URL_MATCHES:
        current = str(page.url)
        try:
            matched = re.search(exp_value, current)
        except re.error as exc:
            raise StepFailure(
                AUTOMATION_ERROR,
                "unsupported_assertion",
                f"'{exp_value}' is not a usable regular expression: {exc}",
            ) from exc
        if not matched:
            raise StepFailure(
                ASSERTION_FAILED,
                "assertion_failed",
                f"the URL '{current}' does not match '{exp_value}'",
            )

    elif exp_type in TITLE_CONTAINS:
        title = str(page.title() or "")
        if exp_value.lower() not in title.lower():
            raise StepFailure(
                ASSERTION_FAILED,
                "assertion_failed",
                f"expected the page title to contain '{exp_value}', but it is '{title}'",
            )

    elif exp_type in ELEMENT_VISIBLE:
        if not exp_selector:
            raise StepFailure(
                AUTOMATION_ERROR,
                "missing_target",
                (
                    f"'{exp_type}' needs the selector of the element it is about; "
                    "no stand-in target is substituted for it"
                ),
            )
        locator = resolve_unique(page, exp_selector, exp_type)
        try:
            visible = bool(locator.is_visible(timeout=DEFAULT_ACTION_TIMEOUT_MS))
        except Exception as exc:
            raise _classify_action_error(exc, exp_selector) from exc
        if not visible:
            raise StepFailure(
                ASSERTION_FAILED,
                "assertion_failed",
                f"the element '{exp_selector}' is not visible",
                selector=exp_selector,
            )

    elif exp_type in ELEMENT_NOT_VISIBLE:
        if not exp_selector:
            raise StepFailure(
                AUTOMATION_ERROR,
                "missing_target",
                f"'{exp_type}' needs the selector of the element it is about",
            )
        try:
            count = page.locator(exp_selector).count()
        except Exception as exc:
            raise StepFailure(
                AUTOMATION_ERROR,
                "selector_invalid",
                f"the selector '{exp_selector}' could not be evaluated: {exc}",
                selector=exp_selector,
            ) from exc
        if count == 0:
            # Absent is not visible, which is what the assertion claims.
            return
        if count > 1:
            raise StepFailure(
                AUTOMATION_ERROR,
                "locator_ambiguous",
                f"{count} elements match '{exp_selector}', so this assertion is undetermined",
                selector=exp_selector,
                candidates=count,
            )
        if bool(page.locator(exp_selector).is_visible(timeout=2000)):
            raise StepFailure(
                ASSERTION_FAILED,
                "assertion_failed",
                f"the element '{exp_selector}' is visible and was expected not to be",
                selector=exp_selector,
            )

    elif exp_type in TEXT_CONTAINS:
        actual = element_text(page, exp_selector, exp_type) if exp_selector else page_text(page)
        if exp_value.lower() not in actual.lower():
            where = f"'{exp_selector}'" if exp_selector else "the page"
            raise StepFailure(
                ASSERTION_FAILED,
                "assertion_failed",
                f"the text '{exp_value}' is not in {where}",
                selector=exp_selector,
            )

    elif exp_type in NOT_TEXT_CONTAINS:
        actual = element_text(page, exp_selector, exp_type) if exp_selector else page_text(page)
        if exp_value.lower() in actual.lower():
            where = f"'{exp_selector}'" if exp_selector else "the page"
            raise StepFailure(
                ASSERTION_FAILED,
                "assertion_failed",
                f"the text '{exp_value}' is in {where} and was expected not to be",
                selector=exp_selector,
            )

    elif exp_type in NO_DIALOG:
        if dialog_logs:
            raise StepFailure(
                ASSERTION_FAILED,
                "dialog_unexpected",
                f"a dialog appeared: {dialog_logs}",
            )

    else:
        raise StepFailure(
            AUTOMATION_ERROR,
            "unsupported_assertion",
            (
                f"'{exp_type}' is not an assertion this runner evaluates. Supported: "
                f"{', '.join(sorted(set(SUPPORTED_EXPECTATIONS)))}."
            ),
        )


def run_test_case(
    page: Any,
    test_case: Dict[str, Any],
    dialog_logs: Optional[List[str]] = None,
    before_step: Any = None,
    after_step: Any = None,
    on_step_error: Any = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Run a test case against an already-open page.

    Separated from browser setup so it can be driven by a fake page in tests
    without launching anything. Returns `(step_results, failure)`, where
    `failure` is `None` when every step and assertion held.

    The hooks are for evidence only - screenshots before and after a step, and
    on failure. None of them can change what a step does.
    """
    dialog_logs = dialog_logs if dialog_logs is not None else []
    results: List[Dict[str, Any]] = []

    for index, step in enumerate(test_case.get("steps") or []):
        if not isinstance(step, dict):
            failure = StepFailure(
                AUTOMATION_ERROR,
                "unsupported_action",
                f"step {index + 1} is not an object",
            ).to_dict()
            failure["step"] = index + 1
            results.append({"step": index + 1, "action": "", "status": "failed", **failure})
            return results, failure

        action, selector, value = _step_fields(step)
        entry: Dict[str, Any] = {"step": index + 1, "action": action, "status": "passed"}
        if selector:
            entry["selector"] = selector

        if before_step is not None:
            before_step(index)

        try:
            _perform_step(page, action, selector, value, step, test_case, dialog_logs)
        except StepFailure as exc:
            failure = exc.to_dict()
            failure["step"] = index + 1
            failure["action"] = action
            entry.update(
                {"status": "failed", "error": exc.detail, "kind": exc.kind, "code": exc.code}
            )
            if exc.candidates is not None:
                entry["candidates"] = exc.candidates
            if on_step_error is not None:
                on_step_error(index)
            results.append(entry)
            return results, failure

        if after_step is not None:
            after_step(index)
        results.append(entry)

    expectations = test_case.get("expected") or []
    if isinstance(expectations, list) and expectations:
        try:
            page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass
        try:
            page.wait_for_timeout(500)
        except Exception:
            pass

        for index, expectation in enumerate(expectations):
            label = f"Expected {index + 1}"
            if not isinstance(expectation, dict):
                failure = StepFailure(
                    AUTOMATION_ERROR,
                    "unsupported_assertion",
                    f"expectation {index + 1} is not an object",
                ).to_dict()
                failure["step"] = label
                results.append({"step": label, "action": "", "status": "failed", **failure})
                return results, failure

            exp_type = str(expectation.get("type", "")).strip().lower()
            entry = {"step": label, "action": exp_type, "status": "passed"}
            try:
                _evaluate_expectation(page, expectation, dialog_logs)
            except StepFailure as exc:
                failure = exc.to_dict()
                failure["step"] = label
                failure["action"] = exp_type
                entry.update(
                    {"status": "failed", "error": exc.detail, "kind": exc.kind, "code": exc.code}
                )
                if exc.candidates is not None:
                    entry["candidates"] = exc.candidates
                results.append(entry)
                return results, failure
            results.append(entry)

    return results, None


def execute_playwright_test(
    test_case: Dict[str, Any], evidence_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes a structured test case using Playwright.
    Captures screenshots ('photos') and network traffic for evidence.
    Optimized for high performance with NO video overhead.
    """
    evidence_dir = evidence_root(evidence_dir)
    os.makedirs(evidence_dir, exist_ok=True)

    test_id = str(test_case.get("test_id") or test_case.get("id") or "test_default")
    name = str(test_case.get("name") or test_id)
    run_timestamp = str(int(time.time()))
    # The id is caller data: only a safe segment of it names a folder (R-R2).
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", test_id).strip(".")[:64] or "test"
    test_evidence_folder = f"{safe_id}_{run_timestamp}"
    test_evidence_dir = os.path.join(evidence_dir, test_evidence_folder)
    os.makedirs(test_evidence_dir, exist_ok=True)

    network_logs: List[Dict[str, Any]] = []
    screenshots: List[str] = []
    steps_results: List[Dict[str, Any]] = []
    dialog_logs: List[str] = []
    failure: Optional[Dict[str, Any]] = None

    def log_request(request: Request):
        try:
            post_data = request.post_data
            if post_data and len(post_data) > 2000:
                post_data = post_data[:2000] + "... (truncated)"
            network_logs.append({
                "type": "request",
                "method": request.method,
                "url": request.url[:500],
                "headers": {k: v for k, v in list(request.headers.items())[:10]},
                "post_data": post_data
            })
        except Exception:
            pass

    def log_response(response: Response):
        try:
            network_logs.append({
                "type": "response",
                "status": response.status,
                "url": response.url[:500],
                "headers": {k: v for k, v in list(response.headers.items())[:10]}
            })
        except Exception:
            pass

    def write_network_logs() -> None:
        try:
            with open(os.path.join(test_evidence_dir, "network_logs.json"), "w") as handle:
                json.dump(network_logs, handle, indent=2)
        except OSError:
            pass

    try:
        with sync_playwright() as playwright:
            # Launch Chromium with a desktop 1440x900 viewport for full SPA layout.
            browser = playwright.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=1,
                ignore_https_errors=True
            )
            page = context.new_page()

            page.on("request", log_request)
            page.on("response", log_response)

            def handle_dialog(dialog) -> None:
                dialog_logs.append(f"{dialog.type}: {dialog.message}")
                dialog.dismiss()

            page.on("dialog", handle_dialog)

            def shoot(label: str) -> None:
                path = os.path.join(test_evidence_dir, label)
                try:
                    page.screenshot(path=path)
                    screenshots.append(f"/evidence/{test_evidence_folder}/{label}")
                except Exception:
                    pass

            steps_results, failure = run_test_case(
                page,
                test_case,
                dialog_logs=dialog_logs,
                before_step=lambda i: shoot(f"step_{i + 1}_before.png"),
                after_step=lambda i: shoot(f"step_{i + 1}_after.png"),
                on_step_error=lambda i: shoot(f"step_{i + 1}_error.png"),
            )

            context.close()
            browser.close()
    except Exception as exc:
        # The browser itself could not be driven: not the application's fault.
        failure = StepFailure(
            ENVIRONMENT_ERROR,
            "navigation_failed",
            f"the browser session could not be completed: {exc}",
        ).to_dict()

    write_network_logs()

    result: Dict[str, Any] = {
        "test_id": test_id,
        "name": name,
        "status": "failed" if failure else "passed",
        "evidence_dir": test_evidence_dir,
        "steps": steps_results,
        "screenshots": screenshots,
        "video_url": "",
        "runner_contract_version": RUNNER_CONTRACT_VERSION,
    }
    if failure:
        result["failure"] = failure
        result["error"] = failure.get("detail", "")
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        target = sys.argv[1]
        print(execute_playwright_test({
            "test_id": "T001",
            "name": f"Navigate to {target}",
            "steps": [
                {"action": "navigate", "input": target},
                {"action": "wait", "input": {"selector": "body"}}
            ]
        }))
    else:
        print("Usage: python playwright_runner.py <target_url>")
