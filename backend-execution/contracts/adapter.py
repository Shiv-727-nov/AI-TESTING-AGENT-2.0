"""Brain-to-Backend Test Case Adapter.

Translates Brain outputs (TestCaseVersion v1, TestSuite v1, app.schemas.TestSuite,
Contract v2, and legacy flat Playwright payloads) into typed Contract v2 specs,
separating UI, API, k6, Security, Unit, and Manual test cases cleanly.
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from contracts.schemas import (
    AdaptedSuite,
    ApplicationContext,
    AssertionSpec,
    AssertionType,
    AuthConfig,
    EngineType,
    ExcludedTestRecord,
    FunctionalUITestSpec,
    LocatorStrategy,
    PerformanceTestSpec,
    SCHEMA_VERSION,
    SecurityTestSpec,
    UIActionType,
    UIStepSpec,
    canonical_assertion_type,
)

# Standard CSS/Playwright selector prefixes or markers that distinguish a real
# DOM selector from a Brain semantic element slug (e.g. "issues-link", "premium_nav").
_SELECTOR_PREFIXES = ("#", ".", "[", "//", "xpath=", "css=", "text=", "role=", "data-testid=")
_COMMON_HTML_TAGS = frozenset({
    "a", "button", "input", "textarea", "select", "form", "main", "header",
    "nav", "footer", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6",
    "div", "span", "p", "ul", "ol", "li", "table", "tr", "td", "th", "img",
    "label", "body",
})

_ROLE_KEYWORDS: Dict[str, str] = {
    "radio": "radio",
    "checkbox": "checkbox",
    "link": "link",
    "button": "button",
    "btn": "button",
    "textbox": "textbox",
    "input": "textbox",
    "field": "textbox",
    "combobox": "combobox",
    "search": "searchbox",
    "tab": "tab",
    "menu": "menu",
    "menuitem": "menuitem",
    "heading": "heading",
}


def looks_like_dom_selector(value: str) -> bool:
    """Return True if `value` is already a CSS, XPath, or Playwright selector."""
    s = value.strip()
    if not s:
        return False
    if s.startswith(_SELECTOR_PREFIXES):
        return True
    if any(tok in s for tok in (":has-text(", ">>", "[", " > ", " + ", " ~ ", "=")):
        return True
    # Bare HTML tag or comma-separated list of tags/selectors (e.g. "form, input")
    parts = [p.strip() for p in s.split(",")]
    if all(p.lower() in _COMMON_HTML_TAGS or p.startswith(("#", ".", "[")) for p in parts if p):
        return True
    return False


def _humanize_slug(slug: str) -> str:
    return re.sub(r"[-_]+", " ", slug).strip()


def _infer_role_from_phrase(phrase: str) -> Optional[str]:
    unquoted = re.sub(r"['\"][^'\"]*['\"]", " ", phrase).lower()
    if re.search(r"\bradio(?:\s+button)?\b", unquoted):
        return "radio"
    if re.search(r"\bcheckbox\b", unquoted):
        return "checkbox"
    best_role: Optional[str] = None
    best_pos = -1
    for kw, role in _ROLE_KEYWORDS.items():
        for m in re.finditer(rf"\b{re.escape(kw)}\b", unquoted):
            if m.end() >= best_pos:
                best_pos = m.end()
                best_role = role
    return best_role


def _build_flow_element_index(flow: Optional[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Index flow screens & elements by (screen_id, element_id) and ('*', element_id)."""
    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not isinstance(flow, dict):
        return index
    for screen in flow.get("screens") or []:
        if not isinstance(screen, dict):
            continue
        sid = str(screen.get("screen_id") or "")
        for el in screen.get("elements") or []:
            if not isinstance(el, dict):
                continue
            eid = str(el.get("element_id") or "")
            if eid:
                index[(sid, eid)] = el
                index.setdefault(("*", eid), el)
    return index


_PROSE_ONLY_NOUNS = re.compile(
    r"\b(?:visibility|area|page|screen|viewport|heading\s+text|instruction\s+text|"
    r"error\s+text|secondary\s+error|main\s+content\s+heading|empty\s+state)\b",
    re.I,
)


def _build_locator(
    raw_target: Optional[str],
    action_phrase: str = "",
    screen_id: Optional[str] = None,
    flow_index: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    explicit_locator: Optional[Dict[str, Any]] = None,
) -> Optional[LocatorStrategy]:
    """Construct a multi-signal LocatorStrategy from explicit selectors, semantic slugs, or Flow hints."""
    if isinstance(explicit_locator, dict) and explicit_locator:
        loc = LocatorStrategy.model_validate(explicit_locator)
        if loc.has_any_signal():
            return loc

    target = str(raw_target).strip() if raw_target else ""
    if not target and not action_phrase:
        return None

    flow_el = None
    if flow_index and target:
        flow_el = flow_index.get((screen_id or "", target)) or flow_index.get(("*", target))

    if target and looks_like_dom_selector(target):
        return LocatorStrategy(primary=target)

    # Extract accessible name / role from flow element or natural language action phrase
    inferred_role = _infer_role_from_phrase(action_phrase)
    inferred_name: Optional[str] = None

    if flow_el:
        inferred_name = str(flow_el.get("label") or "").strip() or None
        el_type = str(flow_el.get("element_type") or "").lower()
        if not inferred_role:
            inferred_role = _infer_role_from_phrase(el_type)

    is_slug_target = bool(target and re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)+", target))
    if not inferred_name and target and not is_slug_target:
        # Human-readable control label provided directly in target
        inferred_name = target

    if not inferred_name and action_phrase:
        cleaned_action = re.sub(r"\s+without\s+.+$", "", action_phrase.strip(), flags=re.I)
        quoted = re.findall(r"['\"]([^'\"]+)['\"]", cleaned_action)
        if quoted:
            inferred_name = quoted[0].strip()
        elif target or not _PROSE_ONLY_NOUNS.search(cleaned_action):
            # e.g., "Click the Issues link" -> "Issues"
            m = re.search(
                r"(?:click|press|tap|focus|locate|check|verify|open|select|hover|read|submit)\s+"
                r"(?:on\s+|into\s+|for\s+)?(?:the\s+|a\s+|an\s+)?"
                r"(.+?)"
                r"(?:\s+(?:radio\s+button|directory\s+link|button\s+label|link|button|btn|input|field|textbox|combobox|radio|checkbox|tab|menu|menuitem|dropdown|area|element|label))?\.?$",
                cleaned_action,
                re.I,
            )
            if m:
                candidate = m.group(1).strip()
                if candidate and not _PROSE_ONLY_NOUNS.search(candidate):
                    # When target is None, only accept if an explicit UI control type was named
                    if target or inferred_role in ("button", "link", "textbox", "searchbox", "combobox", "tab", "radio", "checkbox"):
                        inferred_name = candidate

    if not target and not inferred_name:
        return None

    # Prefer humanized slug as name when action phrase gave a generic noun like "branch button"
    if target and not inferred_name:
        inferred_name = _humanize_slug(target)

    return LocatorStrategy(
        test_id=target or None,
        semantic_id=target or None,
        role=inferred_role,
        name=inferred_name,
        text=inferred_name if inferred_role in (None, "link", "button", "tab", "menuitem", "radio") else None,
        placeholder=inferred_name if inferred_role in ("textbox", "searchbox", "combobox") else None,
        label=inferred_name if inferred_role in ("textbox", "searchbox", "combobox", "checkbox", "radio") else None,
    )


def _extract_step_fields(step: Dict[str, Any]) -> Tuple[str, str, Any]:
    raw_input = step.get("input")
    input_dict = raw_input if isinstance(raw_input, dict) else {}

    action_raw = str(step.get("action") or "").strip()
    target_raw = str(
        step.get("selector")
        or step.get("target")
        or input_dict.get("selector")
        or input_dict.get("target")
        or (raw_input if isinstance(raw_input, str) and step.get("value") is None and action_raw.lower() not in ("navigate", "goto", "open", "url") else "")
        or ""
    ).strip()

    value: Any = None
    for key in ("value", "text", "test_data"):
        if step.get(key) is not None:
            value = step[key]
            break
    if value is None:
        for key in ("value", "text", "test_data", "expected_text", "key", "url", "wait_ms"):
            if input_dict.get(key) is not None:
                value = input_dict[key]
                break
    if value is None and not isinstance(raw_input, dict) and raw_input is not None:
        if action_raw.lower() in ("navigate", "goto", "open", "url", "wait", "wait_for", "delay", "sleep", "press", "keypress"):
            value = raw_input

    return action_raw, target_raw, value


def _translate_step(
    idx: int,
    step: Dict[str, Any],
    screen_id: Optional[str],
    flow_index: Dict[Tuple[str, str], Dict[str, Any]],
) -> Tuple[Optional[UIStepSpec], Optional[str]]:
    """Translate a raw v1/v2/legacy step into a UIStepSpec or return an unsupported reason."""
    action_raw, target_raw, value = _extract_step_fields(step)
    action_lower = action_raw.lower()
    explicit_loc = step.get("locator") if isinstance(step.get("locator"), dict) else None

    # 1. Exact known action primitive
    canonical_map = {
        "navigate": UIActionType.NAVIGATE.value,
        "goto": UIActionType.NAVIGATE.value,
        "open": UIActionType.NAVIGATE.value,
        "url": UIActionType.NAVIGATE.value,
        "click": UIActionType.CLICK.value,
        "press_button": UIActionType.CLICK.value,
        "tap": UIActionType.CLICK.value,
        "submit": UIActionType.CLICK.value,
        "fill": UIActionType.FILL.value,
        "type": UIActionType.FILL.value,
        "input": UIActionType.FILL.value,
        "write": UIActionType.FILL.value,
        "enter": UIActionType.FILL.value,
        "select": UIActionType.SELECT.value,
        "choose": UIActionType.SELECT.value,
        "check": UIActionType.CHECK.value,
        "uncheck": UIActionType.UNCHECK.value,
        "press": UIActionType.PRESS.value,
        "keypress": UIActionType.PRESS.value,
        "keydown": UIActionType.PRESS.value,
        "hover": UIActionType.HOVER.value,
        "focus": UIActionType.FOCUS.value,
        "wait": UIActionType.WAIT_FOR.value,
        "wait_for": UIActionType.WAIT_FOR.value,
        "delay": UIActionType.WAIT_FOR.value,
        "sleep": UIActionType.WAIT_FOR.value,
        "scroll": UIActionType.SCROLL.value,
        "back": UIActionType.GO_BACK.value,
        "go_back": UIActionType.GO_BACK.value,
        "navigate_back": UIActionType.GO_BACK.value,
        "browser_back": UIActionType.GO_BACK.value,
        "history_back": UIActionType.GO_BACK.value,
        "prev_page": UIActionType.GO_BACK.value,
        "previous_page": UIActionType.GO_BACK.value,
        "forward": UIActionType.GO_FORWARD.value,
        "go_forward": UIActionType.GO_FORWARD.value,
        "navigate_forward": UIActionType.GO_FORWARD.value,
        "browser_forward": UIActionType.GO_FORWARD.value,
        "history_forward": UIActionType.GO_FORWARD.value,
        "reload": UIActionType.RELOAD.value,
        "refresh": UIActionType.RELOAD.value,
        "browser_reload": UIActionType.RELOAD.value,
        "browser_refresh": UIActionType.RELOAD.value,
        "page_reload": UIActionType.RELOAD.value,
        "page_refresh": UIActionType.RELOAD.value,
        "assert": UIActionType.ASSERT.value,
        "verify": UIActionType.ASSERT.value,
        "expect": UIActionType.ASSERT.value,
        "check_text": UIActionType.ASSERT.value,
    }

    if action_lower in canonical_map:
        mapped = canonical_map[action_lower]
        if mapped == UIActionType.NAVIGATE.value:
            nav_url = str(value or target_raw or "").strip()
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=mapped,
                value=nav_url,
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None

        if mapped in (
            UIActionType.GO_BACK.value,
            UIActionType.GO_FORWARD.value,
            UIActionType.RELOAD.value,
        ):
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=mapped,
                locator=None,
                value=None,
                timeout_ms=int(step.get("timeout_ms") or 10000),
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None

        if mapped == UIActionType.SELECT.value and target_raw and re.search(
            r"\b(?:role=(?:radio|checkbox)|type=['\"]?(?:radio|checkbox))",
            target_raw,
            re.I,
        ):
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.CLICK.value,
                locator=_build_locator(target_raw, "", screen_id, flow_index, explicit_loc),
                value=None,
                timeout_ms=int(step.get("timeout_ms") or 10000),
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None

        loc = _build_locator(target_raw, "", screen_id, flow_index, explicit_loc)
        # Fix legacy verify steps where someone jammed NL instruction into expected_text with no target
        if mapped == UIActionType.ASSERT.value and not loc and isinstance(value, str) and value.strip().endswith("."):
            return None, f"Step {idx + 1} has non-executable natural-language verification text: {value!r}"
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=mapped,
            locator=loc,
            value=value,
            timeout_ms=int(step.get("timeout_ms") or 10000),
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    # 2. Natural-language Brain step translation (deterministic linguistic mapping)
    has_explicit_selector = bool(target_raw and looks_like_dom_selector(target_raw))
    if not has_explicit_selector:
        if re.search(
            r"\b(?:browser\s+back|back\s+arrow|back\s+button\s+(?:in|of)\s+(?:the\s+)?browser|"
            r"go\s+back|navigate\s+back|step\s+back|history\s+back|"
            r"return\s+to\s+(?:the\s+)?previous\s+page|previous\s+page)\b",
            action_lower,
        ):
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.GO_BACK.value,
                locator=None,
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None
        if re.search(
            r"\b(?:browser\s+forward|forward\s+arrow|forward\s+button\s+(?:in|of)\s+(?:the\s+)?browser|"
            r"go\s+forward|navigate\s+forward|step\s+forward|history\s+forward|"
            r"next\s+page\s+in\s+history)\b",
            action_lower,
        ):
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.GO_FORWARD.value,
                locator=None,
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None
        if re.search(
            r"\b(?:browser\s+reload|browser\s+refresh|reload\s+(?:the\s+)?page|"
            r"refresh\s+(?:the\s+)?page|hard\s+reload|page\s+refresh|page\s+reload)\b",
            action_lower,
        ):
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.RELOAD.value,
                locator=None,
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None

    loc = _build_locator(target_raw, action_raw, screen_id, flow_index, explicit_loc)

    # Passive inspection / observation steps ("Locate...", "Observe...", "Verify...", "Check...", "Read...")
    # Unless step carries explicit test_data for an input/search field, in which case fill it.
    if re.match(r"^(?:observe|locate|check|verify|read|identify|inspect|confirm|ensure)\b", action_lower):
        if value is not None and any(k in action_lower for k in ("input", "search", "field", "textbox", "box")):
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.FILL.value,
                locator=loc,
                value=value,
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None
        if loc and loc.has_any_signal():
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.WAIT_FOR.value,
                locator=loc,
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None
        # Pure observation without a target element: allow assertions[] to carry the check
        return None, None

    if re.match(r"^(?:navigate|go\s+to|visit|open)\b", action_lower):
        url_m = re.search(r"https?://\S+", action_raw)
        nav_val = str(value or (url_m.group(0) if url_m else "") or "").strip()
        if nav_val:
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.NAVIGATE.value,
                value=nav_val,
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None
        if loc:
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.CLICK.value,
                locator=loc,
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None

    if re.search(r"\b(?:click|tap|press\s+the|attempt\s+to\s+click)\b", action_lower):
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=UIActionType.CLICK.value,
            locator=loc,
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    if re.search(r"\b(?:type|enter|fill|search\s+for)\b", action_lower) or re.match(r"^input\b", action_lower) or (
        "focus" in action_lower and value is not None
    ):
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=UIActionType.FILL.value,
            locator=loc,
            value=value,
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    if "focus" in action_lower:
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=UIActionType.FOCUS.value,
            locator=loc,
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    if re.match(r"^scroll\b", action_lower):
        scroll_loc = _build_locator(target_raw, "", screen_id, flow_index, explicit_loc) if target_raw else None
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=UIActionType.SCROLL.value,
            locator=scroll_loc,
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    if re.match(r"^submit\b", action_lower):
        # Natural-language form submission step
        if loc and loc.has_any_signal():
            if loc.role in ("button", "link"):
                return UIStepSpec(
                    step_number=step.get("step_number") or (idx + 1),
                    action=UIActionType.CLICK.value,
                    locator=loc,
                    raw_action=action_raw,
                    raw_target=target_raw or None,
                ), None
            return UIStepSpec(
                step_number=step.get("step_number") or (idx + 1),
                action=UIActionType.PRESS.value,
                locator=loc,
                value="Enter",
                raw_action=action_raw,
                raw_target=target_raw or None,
            ), None
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=UIActionType.PRESS.value,
            value="Enter",
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    if re.search(r"\b(?:select|choose|check)\b", action_lower) and re.search(r"\b(?:radio|checkbox)\b", action_lower):
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=UIActionType.CLICK.value,
            locator=loc,
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    if re.search(r"\b(?:select|choose)\b", action_lower) and value is not None:
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=UIActionType.SELECT.value,
            locator=loc,
            value=value,
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    if re.search(r"\bhover\b", action_lower):
        return UIStepSpec(
            step_number=step.get("step_number") or (idx + 1),
            action=UIActionType.HOVER.value,
            locator=loc,
            raw_action=action_raw,
            raw_target=target_raw or None,
        ), None

    return None, f"Step {idx + 1} has unsupported or ambiguous action: {action_raw!r}"


def _translate_assertions(
    raw_tc: Dict[str, Any],
    screen_id: Optional[str],
    flow_index: Dict[Tuple[str, str], Dict[str, Any]],
    *,
    screen_routes: Optional[Dict[str, str]] = None,
    entry_screen: Optional[str] = None,
    base_url: str = "",
) -> Tuple[List[AssertionSpec], bool, List[str]]:
    """Convert Brain `assertions[]` and legacy `expected[]` into AssertionSpec objects."""
    specs: List[AssertionSpec] = []
    manual_only = False
    issues: List[str] = []

    # 1. Structured `expected` list (legacy / v2)
    raw_expected = raw_tc.get("expected") or []
    if isinstance(raw_expected, list):
        for exp in raw_expected:
            if not isinstance(exp, dict):
                continue
            exp_type = canonical_assertion_type(exp.get("type"))
            if not exp_type or exp_type == "assertion":
                raw_text = str(exp.get("value") or exp.get("assertion") or "").strip()
                if raw_text:
                    parsed, is_man, err = _parse_nl_assertion(
                        raw_text,
                        exp.get("verification_method"),
                        screen_id,
                        flow_index,
                        screen_routes=screen_routes,
                        entry_screen=entry_screen,
                        base_url=base_url,
                    )
                    manual_only = manual_only or is_man
                    if parsed:
                        specs.append(parsed)
                    if err:
                        issues.append(err)
                else:
                    issues.append("Structured expected entry has unsupported type 'assertion' with no predicate")
                continue

            sel = exp.get("selector")
            explicit_loc = exp.get("locator")
            raw_target = exp.get("target")
            if not explicit_loc and isinstance(raw_target, dict):
                explicit_loc = raw_target
            elif sel is None and isinstance(raw_target, str):
                sel = raw_target
            loc = _build_locator(
                str(sel) if isinstance(sel, str) else None,
                "",
                screen_id,
                flow_index,
                explicit_loc if isinstance(explicit_loc, dict) else None,
            )
            attr_name = exp.get("attribute")
            exp_val = exp.get("value")
            if (
                exp_type == AssertionType.ATTRIBUTE_EQUALS.value
                and not (isinstance(attr_name, str) and attr_name.strip())
                and isinstance(exp_val, str)
                and "=" in exp_val
            ):
                lhs, rhs = exp_val.split("=", 1)
                if lhs.strip():
                    attr_name = lhs.strip()
                    exp_val = rhs
            specs.append(AssertionSpec(
                type=exp_type,
                target=loc,
                value=exp_val,
                attribute=attr_name.strip() if isinstance(attr_name, str) and attr_name.strip() else None,
            ))

    # 2. Brain `assertions` list
    raw_assertions = raw_tc.get("assertions") or []
    if isinstance(raw_assertions, list):
        # Skip duplicate structured assertions when `_spec_to_api_dict` mirrored `assertions` into `expected`.
        already_from_expected = bool(raw_expected) and raw_tc.get("schema_version") == SCHEMA_VERSION
        for ast in raw_assertions:
            if isinstance(ast, str):
                parsed, is_man, err = _parse_nl_assertion(
                    ast,
                    None,
                    screen_id,
                    flow_index,
                    screen_routes=screen_routes,
                    entry_screen=entry_screen,
                    base_url=base_url,
                )
                manual_only = manual_only or is_man
                if parsed:
                    specs.append(parsed)
                if err:
                    issues.append(err)
            elif isinstance(ast, dict):
                if already_from_expected and specs:
                    continue
                ast_type = canonical_assertion_type(ast.get("type"))
                if ast_type and ast_type in {t.value for t in AssertionType}:
                    sel = ast.get("selector") or ast.get("target")
                    loc = _build_locator(str(sel) if isinstance(sel, str) else None, "", screen_id, flow_index, ast.get("target") if isinstance(ast.get("target"), dict) else None)
                    attr_name = ast.get("attribute")
                    ast_val = ast.get("value")
                    if (
                        ast_type == AssertionType.ATTRIBUTE_EQUALS.value
                        and not (isinstance(attr_name, str) and attr_name.strip())
                        and isinstance(ast_val, str)
                        and "=" in ast_val
                    ):
                        lhs, rhs = ast_val.split("=", 1)
                        if lhs.strip():
                            attr_name = lhs.strip()
                            ast_val = rhs
                    specs.append(AssertionSpec(
                        type=ast_type,
                        target=loc,
                        value=ast_val,
                        attribute=attr_name.strip() if isinstance(attr_name, str) and attr_name.strip() else None,
                        case_sensitive=bool(ast.get("case_sensitive", False)),
                    ))
                else:
                    text = str(ast.get("assertion") or ast.get("expected") or "").strip()
                    method = str(ast.get("verification_method") or "").strip() or None
                    parsed, is_man, err = _parse_nl_assertion(
                        text,
                        method,
                        screen_id,
                        flow_index,
                        screen_routes=screen_routes,
                        entry_screen=entry_screen,
                        base_url=base_url,
                    )
                    manual_only = manual_only or is_man
                    if parsed:
                        specs.append(parsed)
                    if err:
                        # Recover concrete expected text or screen route from expected_result when assertion prose is generic
                        recovered = (
                            _recover_from_expected_result(
                                raw_tc,
                                method,
                                current_screen_id=screen_id,
                                screen_routes=screen_routes,
                                entry_screen=entry_screen,
                                base_url=base_url,
                            )
                            if not is_man
                            else None
                        )
                        if recovered is not None:
                            specs.append(recovered)
                        else:
                            issues.append(err)

    return specs, manual_only, issues


def _normalize_screen_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")


def _resolve_screen_reference_to_route(
    screen_ref: str,
    *,
    current_screen_id: Optional[str] = None,
    screen_routes: Optional[Dict[str, str]] = None,
    entry_screen: Optional[str] = None,
    base_url: str = "",
) -> Optional[Tuple[str, bool]]:
    """Dynamically resolve a screen identifier or route token against the suite's screen map and base_url."""
    cleaned = str(screen_ref or "").strip().strip("'\"")
    if cleaned.endswith(".") and len(cleaned) > 1:
        cleaned = cleaned[:-1]
    if not cleaned:
        return None
    if cleaned.startswith(("http://", "https://")):
        return cleaned, False
    if cleaned.startswith("/"):
        return cleaned, (cleaned == "/")

    norm_ref = _normalize_screen_token(cleaned)
    if not norm_ref:
        return None

    for sid, route in (screen_routes or {}).items():
        if route and _normalize_screen_token(sid) == norm_ref:
            return route, (route == "/")

    base_path = (urlparse(base_url).path.rstrip("/") if base_url else "") or "/"
    if entry_screen and _normalize_screen_token(entry_screen) == norm_ref:
        return base_path, (base_path == "/")

    if current_screen_id and _normalize_screen_token(current_screen_id) == norm_ref:
        cur_route = (screen_routes or {}).get(current_screen_id)
        if cur_route:
            return cur_route, (cur_route == "/")
        if not entry_screen or _normalize_screen_token(current_screen_id) == _normalize_screen_token(entry_screen):
            return base_path, (base_path == "/")

    return None


def _recover_from_expected_result(
    raw_tc: Dict[str, Any],
    method: Optional[str],
    *,
    current_screen_id: Optional[str] = None,
    screen_routes: Optional[Dict[str, str]] = None,
    entry_screen: Optional[str] = None,
    base_url: str = "",
) -> Optional[AssertionSpec]:
    """Extract concrete quoted UI text or dynamic target screen URL from expected_result when assertions[] is generic."""
    candidates: List[str] = []
    if isinstance(raw_tc.get("expected_result"), str):
        candidates.append(raw_tc["expected_result"])
    if isinstance(raw_tc.get("expected_results"), list):
        candidates.extend(str(x) for x in raw_tc["expected_results"] if isinstance(x, str))

    for text in candidates:
        vis_m = re.search(r"Visible\s+text:\s*([^\"']+)", text, re.I)
        if vis_m:
            return AssertionSpec(
                type=AssertionType.TEXT_CONTAINS.value,
                value=vis_m.group(1).strip().strip("'\""),
                raw_assertion=text,
                verification_method=method,
            )
        quoted = re.findall(r"['\"]([^'\"]+)['\"]", text)
        if quoted:
            return AssertionSpec(
                type=AssertionType.TEXT_CONTAINS.value,
                value=quoted[0],
                raw_assertion=text,
                verification_method=method,
            )
        scr_m = re.search(r"\bon\s+the\s+([A-Za-z0-9/_-]+)\s+(?:screen|page)\b", text, re.I)
        if scr_m:
            resolved = _resolve_screen_reference_to_route(
                scr_m.group(1),
                current_screen_id=current_screen_id,
                screen_routes=screen_routes,
                entry_screen=entry_screen,
                base_url=base_url,
            )
            if resolved is not None:
                route_val, is_exact = resolved
                if route_val == "/" and is_exact:
                    return AssertionSpec(
                        type=AssertionType.URL_MATCHES.value,
                        value=r"^https?://[^/]+/?(?:\?.*|#.*)?$",
                        raw_assertion=text,
                        verification_method="URL",
                    )
                return AssertionSpec(
                    type=AssertionType.URL_CONTAINS.value,
                    value=route_val,
                    raw_assertion=text,
                    verification_method="URL",
                )
    return None


def _extract_url_assertion_target(
    text: str,
    *,
    current_screen_id: Optional[str] = None,
    screen_routes: Optional[Dict[str, str]] = None,
    entry_screen: Optional[str] = None,
    base_url: str = "",
) -> Optional[Tuple[str, bool]]:
    """Extract (url_or_path, is_exact_url) from URL or screen-retention assertion prose."""
    s = text.strip()
    m_url = re.match(
        r"^(?:the\s+)?(?:url\s+(is|equals|contains|includes|ends\s+with)|"
        r"(?:the\s+)?user\s+is\s+redirected\s+to|navigates?\s+to)\s+['\"]?([^\s'\"]+)['\"]?$",
        s,
        re.I,
    )
    if m_url:
        verb = (m_url.group(1) or "").lower()
        raw_val = m_url.group(2).strip()
        if raw_val.endswith(".") and raw_val != ".":
            raw_val = raw_val[:-1]
        is_exact = verb in ("is", "equals")
        return (raw_val or "/"), is_exact

    m_stay = re.match(
        r"^(?:the\s+)?user\s+remains\s+on\s+(?:the\s+)?(.+?)(?:\s+screen|\s+page)?\.?$",
        s,
        re.I,
    )
    if m_stay:
        return _resolve_screen_reference_to_route(
            m_stay.group(1),
            current_screen_id=current_screen_id,
            screen_routes=screen_routes,
            entry_screen=entry_screen,
            base_url=base_url,
        )

    return None


_GENERIC_ROLE_PHRASE = (
    r"radio\s+button|search\s+box|button|btn|link|textbox|searchbox|"
    r"input|field|combobox|checkbox|radio|heading|element|tab|menu|menuitem|dropdown"
)


def _build_assertion_element_locator(el_phrase: str) -> LocatorStrategy:
    """Build a LocatorStrategy from an element-state assertion subject using generic ARIA/HTML role tokens."""
    role = _infer_role_from_phrase(el_phrase)
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", el_phrase)
    if quoted:
        label = quoted[0].strip()
        return LocatorStrategy(
            role=role,
            name=label,
            text=label,
        )
    cleaned_name = re.sub(r"^(?:the|a|an)\s+", "", el_phrase.strip(), flags=re.I)
    cleaned_name = re.sub(
        rf"^(?:{_GENERIC_ROLE_PHRASE})\s+",
        "",
        cleaned_name,
        flags=re.I,
    ).strip()
    cleaned_name = re.sub(
        rf"\s+(?:{_GENERIC_ROLE_PHRASE})$",
        "",
        cleaned_name,
        flags=re.I,
    ).strip()
    is_slug = bool(re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)+", cleaned_name))
    return LocatorStrategy(
        test_id=cleaned_name if is_slug else None,
        semantic_id=cleaned_name if is_slug else None,
        role=role,
        name=_humanize_slug(cleaned_name) if is_slug else cleaned_name,
        text=None if is_slug else cleaned_name,
        label=cleaned_name if role in ("textbox", "searchbox", "combobox", "checkbox", "radio") and not is_slug else None,
        placeholder=cleaned_name if role in ("textbox", "searchbox", "combobox") and not is_slug else None,
    )


def _parse_nl_assertion(
    text: str,
    method: Optional[str],
    screen_id: Optional[str],
    flow_index: Dict[Tuple[str, str], Dict[str, Any]],
    *,
    screen_routes: Optional[Dict[str, str]] = None,
    entry_screen: Optional[str] = None,
    base_url: str = "",
) -> Tuple[Optional[AssertionSpec], bool, Optional[str]]:
    """Parse a natural-language assertion into a machine-verifiable AssertionSpec."""
    if method and method.lower() == "manual":
        return None, True, f"Assertion requires manual verification: {text!r}"

    if not text:
        return None, False, "Empty assertion text"

    lower = text.lower().strip()

    # 1. URL & screen-route assertions
    url_extracted = _extract_url_assertion_target(
        text,
        current_screen_id=screen_id,
        screen_routes=screen_routes,
        entry_screen=entry_screen,
        base_url=base_url,
    )
    if url_extracted is not None:
        url_val, is_exact = url_extracted
        if re.search(r"\{[A-Za-z0-9_-]+\}", url_val):
            pattern = re.escape(url_val)
            pattern = re.sub(r"\\\{[A-Za-z0-9_-]+\\\}", r"[^/?#]+", pattern)
            return AssertionSpec(
                type=AssertionType.URL_MATCHES.value,
                value=pattern,
                raw_assertion=text,
                verification_method=method,
            ), False, None
        if url_val == "/" and is_exact:
            return AssertionSpec(
                type=AssertionType.URL_MATCHES.value,
                value=r"^https?://[^/]+/?(?:\?.*|#.*)?$",
                raw_assertion=text,
                verification_method=method,
            ), False, None
        return AssertionSpec(
            type=AssertionType.URL_CONTAINS.value,
            value=url_val,
            raw_assertion=text,
            verification_method=method,
        ), False, None

    # 2. Quoted UI text assertions
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", text)
    if quoted and (method in (None, "UI text") or "text" in lower or ("heading" in lower and method != "element state")):
        return AssertionSpec(
            type=AssertionType.TEXT_CONTAINS.value,
            value=quoted[0],
            raw_assertion=text,
            verification_method=method,
        ), False, None

    # 3. Element enabled state
    m_en = re.match(
        r"^(.+?)\s+(?:is\s+enabled|is\s+interactable)\.?$",
        text,
        re.I,
    )
    if m_en:
        loc = _build_assertion_element_locator(m_en.group(1).strip())
        return AssertionSpec(
            type=AssertionType.ELEMENT_ENABLED.value,
            target=loc,
            raw_assertion=text,
            verification_method=method,
        ), False, None

    # 4. Element visibility / existence
    m_el = re.match(
        r"^(.+?)\s+(?:is\s+visible|is\s+present|is\s+displayed|is\s+clickable|exists|is\s+shown|"
        r"remains\s+on\s+(?:the\s+)?screen|remains\s+visible|appears)\.?$",
        text,
        re.I,
    )
    if m_el:
        el_phrase = m_el.group(1).strip()
        if re.fullmatch(r"(?:empty\s+state\s+text|error\s+message|success\s+message|warning\s+text)", el_phrase, re.I):
            return None, False, f"Ambiguous assertion without concrete expected text or locator: {text!r}"
        if (method or "").lower() == "ui text" and not quoted and re.search(r"\b(?:notice|message|banner|statement|text|copy)\b$", el_phrase, re.I):
            return None, False, f"Ambiguous UI text assertion without quoted literal: {text!r}"

        loc = _build_assertion_element_locator(el_phrase)
        return AssertionSpec(
            type=AssertionType.ELEMENT_VISIBLE.value,
            target=loc,
            raw_assertion=text,
            verification_method=method,
        ), False, None

    return None, False, f"Ambiguous or unparseable assertion: {text!r}"


def _resolve_route_url(base_url: str, route: Optional[str]) -> str:
    """Join a route or path cleanly onto base_url without duplicating shared path prefixes."""
    if not base_url:
        return route or ""
    if not route:
        return base_url
    if route.startswith(("http://", "https://")):
        return route
    parsed_base = urlparse(base_url)
    origin = f"{parsed_base.scheme}://{parsed_base.netloc}" if parsed_base.scheme and parsed_base.netloc else ""
    base_path = parsed_base.path.rstrip("/")
    route_clean = "/" + route.lstrip("/")
    if origin and base_path and route_clean.startswith(base_path + "/"):
        return origin + route_clean
    if origin and route_clean == base_path:
        return origin + route_clean
    return base_url.rstrip("/") + route_clean


def _match_screen_for_url(url_target: str, screen_ids: List[str], entry_screen: str) -> Optional[str]:
    """Match a discovered or asserted URL target to a secondary screen_id by token overlap."""
    low = url_target.lower().rstrip("/")
    best_sid: Optional[str] = None
    best_score = 0
    for sid in screen_ids:
        if sid == entry_screen:
            continue
        tokens = [t for t in re.split(r"[-_]+", sid.lower()) if t and t not in ("tree", "page", "view", "screen")]
        if not tokens:
            continue
        score = 0
        for tok in tokens:
            if tok in low or (len(tok) >= 4 and tok[:4] in low):
                score += len(tok)
        if score > best_score:
            best_score = score
            best_sid = sid
    return best_sid if best_score > 0 else None


def _infer_screen_navigation(
    raw_qa: List[Dict[str, Any]],
    base_url: str,
    flow: Optional[Dict[str, Any]],
    flow_index: Dict[Tuple[str, str], Dict[str, Any]],
    explicit_routes: Dict[str, str],
    discovered_pages: Optional[List[Dict[str, Any]]] = None,
    navigation_edges: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, str], Dict[str, List[UIStepSpec]], Optional[str]]:
    """Infer route URLs or precondition chains for secondary screen_ids from Flow, suite transitions, and live site discovery."""
    inferred_routes: Dict[str, str] = dict(explicit_routes)
    screen_pre_steps: Dict[str, List[UIStepSpec]] = {}
    flow_entry: Optional[str] = None

    # 1. From approved Flow navigation graph (BFS from entry_screen_id)
    if isinstance(flow, dict) and flow.get("screens"):
        entry = flow.get("entry_screen_id") or flow["screens"][0].get("screen_id")
        if entry:
            flow_entry = str(entry)
            screens_by_id = {s.get("screen_id"): s for s in flow.get("screens") or [] if isinstance(s, dict)}
            queue: List[Tuple[str, List[UIStepSpec]]] = [(flow_entry, [])]
            visited = {flow_entry}
            while queue:
                curr_sid, path_steps = queue.pop(0)
                if path_steps:
                    screen_pre_steps[curr_sid] = path_steps
                for edge in flow.get("navigation") or []:
                    if not isinstance(edge, dict) or edge.get("from_screen_id") != curr_sid:
                        continue
                    nxt = edge.get("to_screen_id")
                    if not nxt or nxt in visited:
                        continue
                    act_id = edge.get("action_id")
                    curr_screen = screens_by_id.get(curr_sid, {})
                    act_obj = next(
                        (a for a in (curr_screen.get("actions") or []) if isinstance(a, dict) and a.get("action_id") == act_id),
                        None,
                    )
                    el_id = act_obj.get("element_id") if act_obj else None
                    desc = str((act_obj or {}).get("description") or "")
                    loc = _build_locator(el_id, desc, curr_sid, flow_index)
                    if loc and loc.has_any_signal():
                        step = UIStepSpec(
                            step_number=len(path_steps) + 1,
                            action=UIActionType.CLICK.value,
                            locator=loc,
                            raw_action=desc or f"Navigate to {nxt}",
                            raw_target=el_id,
                        )
                        visited.add(str(nxt))
                        queue.append((str(nxt), [*path_steps, step]))

    # 2. From URL-transition functional tests in raw_qa matched by screen_id tokens
    seen_screens: List[str] = []
    for tc in raw_qa:
        sid = tc.get("screen_id")
        if sid and str(sid) not in seen_screens:
            seen_screens.append(str(sid))

    if not seen_screens:
        return inferred_routes, screen_pre_steps, flow_entry

    entry_screen = flow_entry or seen_screens[0]
    base_path = urlparse(base_url).path.rstrip("/") if base_url else ""

    for tc in raw_qa:
        from_sid = str(tc.get("screen_id") or "")
        if not from_sid:
            continue

        url_target: Optional[str] = None
        for ast in tc.get("assertions") or []:
            if isinstance(ast, dict) and str(ast.get("verification_method") or "").upper() == "URL":
                extracted = _extract_url_assertion_target(
                    str(ast.get("assertion") or ""),
                    current_screen_id=from_sid,
                    screen_routes=inferred_routes,
                    entry_screen=entry_screen,
                    base_url=base_url,
                )
                if extracted is not None:
                    url_target = extracted[0]
                    break
        if not url_target:
            continue

        # Ignore links returning to entry base path
        if url_target.rstrip("/") == base_path:
            continue

        target_sid = _match_screen_for_url(url_target, seen_screens, entry_screen)
        if not target_sid:
            continue

        # Only infer a static route URL when url_target has no dynamic template placeholders
        is_template_route = bool(re.search(r"\{[A-Za-z0-9_-]+\}", url_target))
        if url_target.startswith("/") and not is_template_route:
            parent_route = inferred_routes.get(from_sid, "").rstrip("/")
            overlap = parent_route.split("/")[-1] if parent_route else ""
            if overlap and not url_target.startswith(parent_route) and f"/{overlap}/" in url_target:
                suffix = url_target.split("/" + overlap, 1)[-1]
                inferred_routes.setdefault(target_sid, parent_route + suffix)
            else:
                inferred_routes.setdefault(target_sid, url_target)

        transition_steps: List[UIStepSpec] = []
        for idx_s, raw_s in enumerate(tc.get("steps") or []):
            if not isinstance(raw_s, dict):
                continue
            sp, _ = _translate_step(idx_s, raw_s, from_sid, flow_index)
            if sp and sp.action in (
                UIActionType.CLICK.value,
                UIActionType.FILL.value,
                UIActionType.PRESS.value,
                UIActionType.SELECT.value,
                UIActionType.CHECK.value,
            ):
                transition_steps.append(sp)
        if transition_steps:
            base_chain = screen_pre_steps.get(from_sid, [])
            screen_pre_steps.setdefault(target_sid, [*base_chain, *transition_steps])

    # 3. Enrich remaining secondary screens dynamically from live website discovery (pages & navigation links)
    for pg in discovered_pages or []:
        if not isinstance(pg, dict):
            continue
        pg_path = str(pg.get("path") or "").strip()
        if not pg_path or pg_path.rstrip("/") == base_path:
            continue
        matched_sid = _match_screen_for_url(pg_path, seen_screens, entry_screen)
        if matched_sid and matched_sid not in inferred_routes:
            inferred_routes[matched_sid] = pg_path

    for edge in navigation_edges or []:
        if not isinstance(edge, dict):
            continue
        to_url = str(edge.get("to_url") or "").strip()
        link_text = str(edge.get("link_text") or "").strip()
        to_path = urlparse(to_url).path if to_url else ""
        probe = f"{to_path} {link_text}".strip()
        if not probe or to_path.rstrip("/") == base_path:
            continue
        matched_sid = _match_screen_for_url(probe, seen_screens, entry_screen)
        if not matched_sid:
            continue
        if to_path and to_path.startswith("/") and matched_sid not in inferred_routes:
            inferred_routes[matched_sid] = to_path
        if link_text and matched_sid not in screen_pre_steps:
            link_loc = LocatorStrategy(role="link", name=link_text, text=link_text)
            screen_pre_steps[matched_sid] = [
                UIStepSpec(
                    step_number=1,
                    action=UIActionType.CLICK.value,
                    locator=link_loc,
                    raw_action=f"Click {link_text}",
                    raw_target=link_text,
                )
            ]

    return inferred_routes, screen_pre_steps, entry_screen


_UI_NOISE_TOKENS = {
    "button",
    "btn",
    "input",
    "field",
    "link",
    "element",
    "area",
    "dropdown",
    "menu",
    "tab",
    "label",
    "textbox",
    "icon",
    "control",
    "section",
    "the",
    "a",
    "an",
}


def _tokenize_locator_hint(text: Optional[str]) -> List[str]:
    if not text:
        return []
    raw_tokens = [tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if tok]
    meaningful = [tok for tok in raw_tokens if tok not in _UI_NOISE_TOKENS]
    return meaningful or raw_tokens


def _enrich_assertion_locators_from_steps(
    steps: List[UIStepSpec],
    assertions: List[AssertionSpec],
) -> None:
    """Propagate step semantic_id/test_id onto matching visibility assertions as fallback signals."""
    step_candidates: List[Tuple[List[str], LocatorStrategy]] = []
    for st in steps:
        if not st.locator or (not st.locator.semantic_id and not st.locator.test_id):
            continue
        hint = st.locator.semantic_id or st.locator.test_id
        tokens = _tokenize_locator_hint(hint)
        if tokens:
            step_candidates.append((tokens, st.locator))

    if not step_candidates:
        return

    vis_types = {
        AssertionType.ELEMENT_VISIBLE.value,
        AssertionType.ELEMENT_NOT_VISIBLE.value,
        AssertionType.ELEMENT_ENABLED.value,
    }
    for assertion in assertions:
        if assertion.type not in vis_types or not assertion.target:
            continue
        if assertion.target.test_id or assertion.target.semantic_id or assertion.target.primary:
            continue
        hint_text = (
            assertion.target.name
            or assertion.target.text
            or assertion.target.label
            or assertion.target.placeholder
        )
        assert_tokens = _tokenize_locator_hint(hint_text)
        if not assert_tokens:
            continue
        assert_set = set(assert_tokens)

        best_loc: Optional[LocatorStrategy] = None
        best_score = -1
        for step_tokens, step_loc in step_candidates:
            step_set = set(step_tokens)
            overlap = assert_set & step_set
            if not overlap:
                continue
            if assert_tokens == step_tokens:
                best_loc = step_loc
                break
            if assert_set.issubset(step_set) or step_set.issubset(assert_set):
                if len(overlap) > best_score:
                    best_score = len(overlap)
                    best_loc = step_loc

        if best_loc is not None:
            if not assertion.target.semantic_id and best_loc.semantic_id:
                assertion.target.semantic_id = best_loc.semantic_id
            if not assertion.target.test_id and best_loc.test_id:
                assertion.target.test_id = best_loc.test_id


def _steps_start_with(steps: List[UIStepSpec], prefix: List[UIStepSpec]) -> bool:
    if not prefix or len(steps) < len(prefix):
        return False
    for actual, pre in zip(steps, prefix):
        if actual.action != pre.action:
            return False
        actual_sig = actual.locator.semantic_id if actual.locator else None
        pre_sig = pre.locator.semantic_id if pre.locator else None
        if actual_sig != pre_sig:
            return False
    return True


def _adapt_qa_case(
    raw_tc: Dict[str, Any],
    base_url: str,
    flow_index: Dict[Tuple[str, str], Dict[str, Any]],
    screen_routes: Dict[str, str],
    screen_pre_steps: Optional[Dict[str, List[UIStepSpec]]] = None,
    entry_screen: Optional[str] = None,
) -> Tuple[Optional[FunctionalUITestSpec], Optional[Dict[str, Any]], Optional[PerformanceTestSpec], Optional[SecurityTestSpec], Optional[ExcludedTestRecord]]:
    test_id = str(raw_tc.get("test_id") or raw_tc.get("id") or "TC_UNKNOWN")
    title = str(raw_tc.get("title") or raw_tc.get("name") or f"Test {test_id}")
    category = str(raw_tc.get("category") or "functional").lower()
    test_level = str(raw_tc.get("test_level") or "UI").upper()
    engine_raw = str(raw_tc.get("engine") or "").lower()

    # Route by explicit engine / category / level
    if engine_raw == EngineType.UNIT.value or test_level == "UNIT":
        return None, None, None, None, ExcludedTestRecord(
            test_id=test_id,
            title=title,
            engine=EngineType.UNIT,
            reason="Unit test case is not executable in Playwright browser engine.",
            raw_category=category,
        )

    if engine_raw == EngineType.K6.value or category in ("performance", "load", "stress"):
        target_u = str(raw_tc.get("target_url") or raw_tc.get("url") or base_url or "")
        perf = PerformanceTestSpec(
            test_id=test_id,
            title=title,
            target_url=target_u,
            vus=int(raw_tc.get("vus") or 10),
            duration=str(raw_tc.get("duration") or "10s"),
            thresholds=raw_tc.get("thresholds") or {"max_error_rate": 0.05},
        )
        return None, None, perf, None, None

    if engine_raw == EngineType.SECURITY.value or category == "security":
        target_u = str(raw_tc.get("target_url") or raw_tc.get("url") or base_url or "")
        sec = SecurityTestSpec(
            test_id=test_id,
            title=title,
            target_url=target_u,
        )
        return None, None, None, sec, None

    if engine_raw == EngineType.API.value or test_level == "API":
        return None, raw_tc, None, None, None

    # Roundtrip fast-path: Contract v2 spec already produced by `/parse-document` or `/parse-text`
    if (
        raw_tc.get("schema_version") == SCHEMA_VERSION
        and isinstance(raw_tc.get("steps"), list)
        and all(isinstance(s, dict) for s in raw_tc["steps"])
    ):
        ui_spec = FunctionalUITestSpec.model_validate(raw_tc)
        screen_id = ui_spec.application_context.screen_id
        route = ui_spec.application_context.route or (screen_routes.get(screen_id) if screen_id else None)
        explicit_url = str(ui_spec.target_url or raw_tc.get("url") or "").strip()
        if not explicit_url and base_url:
            explicit_url = _resolve_route_url(base_url, route)

        if base_url and not ui_spec.application_context.base_url:
            ui_spec.application_context.base_url = base_url
        if route and not ui_spec.application_context.route:
            ui_spec.application_context.route = route
        if explicit_url and not ui_spec.target_url:
            ui_spec.target_url = explicit_url

        if not route and screen_id and screen_pre_steps and screen_id in screen_pre_steps:
            pre_clicks = screen_pre_steps[screen_id]
            has_nav = bool(ui_spec.steps and ui_spec.steps[0].action == UIActionType.NAVIGATE.value)
            if not has_nav and not _steps_start_with(ui_spec.steps, pre_clicks):
                if ui_spec.steps or ui_spec.assertions:
                    ui_spec.steps = [*[s.model_copy(deep=True) for s in pre_clicks], *ui_spec.steps]

        if explicit_url and (not ui_spec.steps or ui_spec.steps[0].action != UIActionType.NAVIGATE.value):
            if ui_spec.steps or ui_spec.assertions:
                ui_spec.steps.insert(
                    0,
                    UIStepSpec(
                        step_number=0,
                        action=UIActionType.NAVIGATE.value,
                        value=explicit_url,
                    ),
                )
        for s_idx, s in enumerate(ui_spec.steps, start=1):
            s.step_number = s_idx
        _enrich_assertion_locators_from_steps(ui_spec.steps, ui_spec.assertions)
        return ui_spec, None, None, None, None

    screen_id = raw_tc.get("screen_id")
    route = raw_tc.get("route") or (screen_routes.get(screen_id) if screen_id else None)
    explicit_url = str(raw_tc.get("url") or raw_tc.get("target_url") or "").strip()
    if not explicit_url and base_url:
        explicit_url = _resolve_route_url(base_url, route)

    unsupported_reasons: List[str] = []
    translated_steps: List[UIStepSpec] = []
    raw_steps = raw_tc.get("steps") or []

    for idx, st in enumerate(raw_steps):
        if not isinstance(st, dict):
            unsupported_reasons.append(f"Step {idx + 1} is not a structured object")
            continue
        spec, err = _translate_step(idx, st, screen_id, flow_index)
        if err:
            unsupported_reasons.append(err)
        elif spec is not None:
            translated_steps.append(spec)

    assertions, manual_only, assert_issues = _translate_assertions(
        raw_tc,
        screen_id,
        flow_index,
        screen_routes=screen_routes,
        entry_screen=entry_screen,
        base_url=base_url,
    )
    if str(raw_tc.get("verification_method") or "").strip().lower() == "manual" or bool(raw_tc.get("manual_only")):
        if not manual_only:
            unsupported_reasons.append("Test case requires manual verification and cannot be reliably automated.")
        manual_only = True
    unsupported_reasons.extend(assert_issues)

    # Prepend click-navigation preconditions for secondary screens that have no direct route URL
    if not route and screen_id and screen_pre_steps and screen_id in screen_pre_steps:
        if translated_steps or assertions:
            pre_clicks = [s.model_copy(deep=True) for s in screen_pre_steps[screen_id]]
            translated_steps = [*pre_clicks, *translated_steps]

    # Prepend navigate if we have a target_url and the first step isn't already navigate
    if explicit_url and (not translated_steps or translated_steps[0].action != UIActionType.NAVIGATE.value):
        # Only prepend navigate if steps exist OR assertions exist (never turn a completely empty test into a pass)
        if translated_steps or assertions:
            translated_steps.insert(
                0,
                UIStepSpec(
                    step_number=0,
                    action=UIActionType.NAVIGATE.value,
                    value=explicit_url,
                ),
            )
    for s_idx, s in enumerate(translated_steps, start=1):
        s.step_number = s_idx

    # If a UI step is purely WAIT_FOR on a target and there are no assertions, keep step and add ELEMENT_VISIBLE assertion if target is clear
    if not assertions and any(s.action == UIActionType.WAIT_FOR.value and s.locator for s in translated_steps):
        for s in translated_steps:
            if s.action == UIActionType.WAIT_FOR.value and s.locator:
                assertions.append(AssertionSpec(
                    type=AssertionType.ELEMENT_VISIBLE.value,
                    target=s.locator,
                    raw_assertion=s.raw_action,
                ))
                break

    auth_cfg = AuthConfig()
    if isinstance(raw_tc.get("auth"), dict):
        auth_cfg = AuthConfig.model_validate(raw_tc["auth"])
    elif isinstance(raw_tc.get("authentication"), dict):
        auth_meta = raw_tc["authentication"]
        raw_profile = auth_meta.get("profile")
        profile_name = str(raw_profile).strip() if isinstance(raw_profile, str) and raw_profile.strip() else None
        if auth_meta.get("required"):
            inline_state = auth_meta.get("storage_state") if isinstance(auth_meta.get("storage_state"), dict) else None
            state_path = auth_meta.get("storage_state_path") if isinstance(auth_meta.get("storage_state_path"), str) else None
            if inline_state or (state_path and state_path.strip()):
                auth_cfg = AuthConfig(
                    required=True,
                    mode="storage_state",
                    profile=profile_name,
                    storage_state=inline_state,
                    storage_state_path=state_path.strip() if state_path and state_path.strip() else None,
                )
            elif auth_meta.get("satisfied") is True and profile_name and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", profile_name):
                auth_cfg = AuthConfig(
                    required=True,
                    mode="storage_state",
                    profile=profile_name,
                    storage_state_path=f"{profile_name}.storage-state.json",
                )
            else:
                auth_cfg = AuthConfig(required=True, mode="none", profile=profile_name)
        elif profile_name:
            auth_cfg = AuthConfig(required=False, mode="none", profile=profile_name)

    if raw_tc.get("executable") is False and (not translated_steps or not assertions):
        readiness = raw_tc.get("execution_readiness")
        if isinstance(readiness, dict):
            for r in readiness.get("reasons") or []:
                if isinstance(r, str) and r.strip() and r.strip() not in unsupported_reasons:
                    unsupported_reasons.append(r.strip())

    test_data_dict: Dict[str, Any] = {}
    if isinstance(raw_tc.get("test_data"), dict):
        test_data_dict = dict(raw_tc["test_data"])
    elif raw_tc.get("test_data") is not None:
        test_data_dict = {"default": raw_tc["test_data"]}

    _enrich_assertion_locators_from_steps(translated_steps, assertions)

    normalized_source_refs: List[Dict[str, Any]] = []
    raw_refs = raw_tc.get("source_refs")
    if isinstance(raw_refs, list):
        for ref in raw_refs:
            if isinstance(ref, dict):
                normalized_source_refs.append(ref)
            elif isinstance(ref, str) and ref.strip():
                normalized_source_refs.append({"segment_id": ref.strip()})

    ui_spec = FunctionalUITestSpec(
        schema_version=SCHEMA_VERSION,
        test_id=test_id,
        title=title,
        objective=raw_tc.get("objective"),
        test_level=test_level,
        category=category,
        priority=str(raw_tc.get("priority") or "medium"),
        tags=list(raw_tc.get("tags") or []),
        application_context=ApplicationContext(
            base_url=base_url or explicit_url or None,
            screen_id=screen_id,
            route=route,
            application_area=raw_tc.get("application_area"),
        ),
        target_url=explicit_url or None,
        preconditions=list(raw_tc.get("preconditions") or []),
        dependencies=list(raw_tc.get("dependencies") or []),
        auth=auth_cfg,
        test_data=test_data_dict,
        steps=translated_steps,
        assertions=assertions,
        cleanup=list(raw_tc.get("cleanup") or []),
        timeout_ms=int(raw_tc.get("timeout_ms") or 30000),
        source_refs=normalized_source_refs,
        manual_only=manual_only,
        unsupported_reasons=unsupported_reasons,
    )
    return ui_spec, None, None, None, None


def adapt_payload(
    payload: Any,
    base_url: str = "",
    flow: Optional[Dict[str, Any]] = None,
    screen_routes: Optional[Dict[str, str]] = None,
    discovered_pages: Optional[List[Dict[str, Any]]] = None,
    navigation_edges: Optional[List[Dict[str, Any]]] = None,
) -> AdaptedSuite:
    """Adapt any supported Brain, v1, v2, or legacy test suite payload into typed engine queues."""
    flow_index = _build_flow_element_index(flow)
    routes = screen_routes or {}
    ui_tests: List[FunctionalUITestSpec] = []
    api_tests: List[Dict[str, Any]] = []
    perf_tests: List[PerformanceTestSpec] = []
    sec_tests: List[SecurityTestSpec] = []
    excluded: List[ExcludedTestRecord] = []
    warnings: List[str] = []

    raw_qa: List[Dict[str, Any]] = []
    raw_dev: List[Dict[str, Any]] = []
    source_format = "unknown"

    if isinstance(payload, dict):
        # 1. Brain TestCaseVersion envelope: { id, version_no, test_suite: { qa, developer } }
        if isinstance(payload.get("test_suite"), dict):
            source_format = "brain_test_case_version_v1"
            suite = payload["test_suite"]
            raw_qa = [x for x in (suite.get("qa") or []) if isinstance(x, dict)]
            raw_dev = [x for x in (suite.get("developer") or []) if isinstance(x, dict)]
        # 2. Direct TestSuite: { qa, developer }
        elif "qa" in payload or "developer" in payload:
            source_format = "brain_test_suite_v1"
            raw_qa = [x for x in (payload.get("qa") or []) if isinstance(x, dict)]
            raw_dev = [x for x in (payload.get("developer") or []) if isinstance(x, dict)]
        # 3. Contract v2 or FullExecutionRequest: { tests, api_tests, performance_tests, security_tests }
        elif "tests" in payload or "ui_tests" in payload:
            source_format = "contract_v2" if payload.get("schema_version") == SCHEMA_VERSION else "execution_request"
            raw_qa = [x for x in (payload.get("ui_tests") or payload.get("tests") or []) if isinstance(x, dict)]
            api_tests.extend([x for x in (payload.get("api_tests") or []) if isinstance(x, dict)])
            for p in payload.get("performance_tests") or []:
                if isinstance(p, dict):
                    perf_tests.append(PerformanceTestSpec.model_validate(p))
            for s in payload.get("security_tests") or []:
                if isinstance(s, dict):
                    sec_tests.append(SecurityTestSpec.model_validate(s))
        # 4. Single test case dict
        elif "test_id" in payload or "id" in payload or "steps" in payload:
            source_format = "single_test_case"
            raw_qa = [payload]
        else:
            warnings.append("Unrecognized payload object structure; no test cases extracted.")
    elif isinstance(payload, list):
        source_format = "test_case_list"
        raw_qa = [x for x in payload if isinstance(x, dict)]
    else:
        warnings.append(f"Unsupported payload type: {type(payload).__name__}")

    # Developer unit tests are explicitly excluded from Playwright browser execution
    for dev in raw_dev:
        tid = str(dev.get("test_id") or dev.get("id") or "UT_UNKNOWN")
        title = str(dev.get("title") or dev.get("name") or tid)
        excluded.append(ExcludedTestRecord(
            test_id=tid,
            title=title,
            engine=EngineType.UNIT,
            reason="Developer unit test cannot execute in browser engine (requires unit test runner such as pytest/jest/vitest).",
            raw_category="unit",
        ))

    inferred_routes, screen_pre_steps, entry_screen = _infer_screen_navigation(
        raw_qa,
        base_url,
        flow,
        flow_index,
        routes,
        discovered_pages=discovered_pages,
        navigation_edges=navigation_edges,
    )

    for tc in raw_qa:
        # Guard against accidentally passed suite wrappers inside a list
        if isinstance(tc.get("test_suite"), dict) and not tc.get("steps"):
            nested = adapt_payload(
                tc,
                base_url=base_url,
                flow=flow,
                screen_routes=routes,
                discovered_pages=discovered_pages,
                navigation_edges=navigation_edges,
            )
            ui_tests.extend(nested.ui_tests)
            api_tests.extend(nested.api_tests)
            perf_tests.extend(nested.performance_tests)
            sec_tests.extend(nested.security_tests)
            excluded.extend(nested.excluded_tests)
            warnings.extend(nested.warnings)
            continue

        # Detect unit test misplaced into qa list
        if tc.get("function_under_test") or tc.get("mocks_needed") is not None and "steps" not in tc:
            excluded.append(ExcludedTestRecord(
                test_id=str(tc.get("test_id") or tc.get("id") or "UT"),
                title=str(tc.get("title") or tc.get("name") or "Unit Test"),
                engine=EngineType.UNIT,
                reason="Unit test payload excluded from Playwright UI queue.",
                raw_category="unit",
            ))
            continue

        ui, api, perf, sec, excl = _adapt_qa_case(
            tc,
            base_url,
            flow_index,
            inferred_routes,
            screen_pre_steps=screen_pre_steps,
            entry_screen=entry_screen,
        )
        if ui is not None:
            ui_tests.append(ui)
        if api is not None:
            api_tests.append(api)
        if perf is not None:
            perf_tests.append(perf)
        if sec is not None:
            sec_tests.append(sec)
        if excl is not None:
            excluded.append(excl)

    return AdaptedSuite(
        source_format=source_format,
        ui_tests=ui_tests,
        api_tests=api_tests,
        performance_tests=perf_tests,
        security_tests=sec_tests,
        excluded_tests=excluded,
        warnings=warnings,
    )
