"""The Playwright walkthrough recorder.

Opens a headed Chromium, lets a human drive it, and records what happened as a
`WalkthroughCapture`. Playwright is imported inside `start`, so it stays an
optional dependency and importing this module costs nothing.

**How actions are observed.** An init script is added to every page before its
own scripts run; it listens for `click`, `change`, `submit` and `keydown` in the
capture phase and reports each through a binding the recorder exposes. That is
event-driven rather than polled, so nothing is missed and nothing is invented.
Screens are observed on load and after each navigation, and a navigation
observation is emitted when the URL changes, linked back to the most recent
action as its `trigger_index`.

**One user act is one observation.** A DOM event is not an act: ticking a
checkbox fires `click` and then `change`, and submitting a form with Enter fires
`keydown`, then a *synthetic* `click` the browser dispatches on the form's
default button, then `submit` — four reports for one act, one of them asserting
a button click nobody made. A real capture held 18 clicks beside 18 fills on a
single textbox: 140 interaction observations for 45 distinct interactions, and
`app.flow.completeness` requires a citation for every one of them. So the report
that *completes* an act withdraws the ones that led to it, and only once it
actually arrives: see `Recorder._withdrawn_by`. The verb comes from the control
rather than the event (`_CHANGE_VERBS`), so a tick is `check`, clearing it is
`uncheck`, and choosing in a dropdown is `select`.

**A target that is not a control is not evidence.** A click whose nearest
interactive ancestor is nothing at all is a click on the page, and reporting the
raw target instead recorded an interaction on role `html` whose accessible name
was the page's inline JavaScript. Such a report is discarded at both ends —
`report` in the script and `_on_action` here, which is the boundary every report
must cross. A `submit` on a form is kept, because that one is a real act.

**Accessibility first.** Controls, buttons and links are identified by ARIA
role and accessible name, not by CSS path. Those are what a human would call
them, they survive a re-style, and they are what future test execution would
locate by — so the capture stays useful beyond flow reconstruction.

**Nothing secret is captured**, because the capture contracts have nowhere to
put it: no field for a typed value, a cookie, a token or a header. The observer
script deliberately reports only the target's role and name, never
`event.target.value`. See `app.ingestion.walkthrough` -> Privacy.

The keyboard listener is the one place a typed character could have leaked, so
`REPORTABLE_KEYS` is an allowlist of two named keys: `e.key` reaches a payload
for nothing else, which is what keeps the observer from being a keylogger. The
only control property read is `checked`, because the contract distinguishes
`check` from `uncheck` and nothing else can tell them apart.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from app.core.errors import AppError
from app.ingestion.walkthrough import (
    ActionObservation,
    ActionTarget,
    Control,
    Link,
    NavigationObservation,
    Observation,
    ScreenObservation,
    WalkthroughCapture,
    screen_key_for,
)
from app.walkthrough.window import (
    WindowNotMaximizedError,
    WindowState,
    context_options,
    launch_options,
    maximize_window,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from playwright.sync_api import Page

logger = logging.getLogger(__name__)

#: DOM events whose verb the event alone settles.
_EVENT_VERBS: dict[str, str] = {
    "click": "click",
    "submit": "submit",
}

#: ARIA role -> the verb a `change` on that control means.
#:
#: A `change` says the user *committed* a value, so the control decides the
#: word. Every `change` used to map to `fill`, which made a checkbox tick read
#: "fills in the Terms checkbox" and a dropdown choice read "fills in the
#: Country combobox" — and left `check`, `uncheck` and `select` unreachable
#: although the capture contract declares all three. A role not named here is a
#: field, so `fill` remains the default.
_CHANGE_VERBS: dict[str, str] = {
    "checkbox": "check",
    "menuitemcheckbox": "check",
    "menuitemradio": "check",
    "radio": "check",
    "switch": "check",
    "combobox": "select",
    "listbox": "select",
}

#: The verbs `_CHANGE_VERBS` can produce that have an opposite, so a cleared
#: control is reported as `uncheck` rather than as `check`.
_CHECK_VERBS = frozenset({"check"})

#: Verbs that record a committed value. One of these withdraws the `click`
#: that opened the control — see `Recorder._withdrawn_by`.
_COMMIT_VERBS = frozenset({"check", "fill", "select", "uncheck"})

#: Keys the observer may report, and the only ones that can reach a payload.
#:
#: An allowlist rather than a filter, for the reason the capture contracts have
#: no field for a typed value: a listener that forwarded `e.key` for arbitrary
#: keys would be a keylogger, and no amount of downstream scrubbing would make
#: it not one. `Enter` means "confirm" and `Escape` means "dismiss", which are
#: acts on the application. `Tab` is deliberately absent: it moves focus rather
#: than doing anything, and a user tabbing through a ten-field form would add
#: ten observations that `app.flow.completeness` then requires a citation for.
REPORTABLE_KEYS = frozenset({"Enter", "Escape"})

#: The one reportable key that can cause a form submission, so only a press
#: of it is superseded by the `submit` that follows.
SUBMIT_KEY = "Enter"

#: The role a form's default submit control resolves to, which is where a
#: browser dispatches the synthetic click of an implicit submission. Both
#: `<button>` and `<input type="submit">` land here, so the rule needs no
#: knowledge of which one a page used.
_DEFAULT_SUBMIT_ROLE = "button"

#: Roles that mean the observer found no interactive target. A report carrying
#: one is discarded: `app.flow.completeness` requires every recorded
#: interaction to be represented, so admitting a click on the page background
#: would oblige the model to invent an action for it. The real capture recorded
#: a click on role `html` whose accessible name was the page's inline
#: JavaScript. `form` is handled separately, because a `submit` on a form is a
#: real act while a click on its padding is not.
_STRUCTURAL_ROLES = frozenset(
    {
        "article",
        "aside",
        "body",
        "div",
        "element",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "header",
        "html",
        "img",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "path",
        "section",
        "span",
        "svg",
        "table",
        "tbody",
        "td",
        "th",
        "thead",
        "tr",
        "ul",
    }
)

#: What the observer prefixes its console warnings with, so only those are
#: forwarded to the Python log.
_CONSOLE_PREFIX = "walkthrough recorder:"

#: How long one pump waits. Short enough that a navigation is noticed while
#: the operator is still walking through, long enough not to spin.
DEFAULT_PUMP_MS = 250

#: Visible page text is captured for context; the renderer caps what reaches a
#: segment. Kept bounded here too so a capture file stays a reasonable size.
MAX_CAPTURED_TEXT_CHARS = 4000

#: How many times one screen may be described again after an interaction.
#:
#: Re-observation exists because a great deal happens without the URL changing:
#: a control is revealed, a dialog opens, a field reports a validation error, a
#: client-rendered view replaces another. None of that was ever recorded —
#: screens were described on load and after navigation only — so a flow
#: reconstructed from such an application could not mention any of it.
#:
#: The bound is what stops that becoming unbounded growth. A page that changes
#: on a timer, or one whose text carries a clock, would otherwise be described
#: again after every single interaction for as long as the recording lasts. Once
#: a screen has been described this many times, further interactions on it are
#: still recorded — only the re-description stops.
MAX_RESCREENS_PER_SCREEN = 20

#: The accessible name, computed the way a browser computes it. Shared by both
#: injected scripts, because a control's name has to mean the same thing
#: whether it was described with its screen or reported when it was clicked.
#:
#: **Why not `textContent`.** That is what this replaces, and it is wrong in two
#: ways that each produce a name no locator can ever match:
#:
#: * it reads `aria-hidden` subtrees, which the name computation skips. A page
#:   that shows a label and repeats it for screen readers - the common pattern -
#:   was recorded as `HomesHomes`, `PricePrice filter`, `ServicesServices`;
#: * it runs block-level children together with no separator, where the
#:   computation inserts one. `Guests` above `Add guests` was recorded as
#:   `GuestsAdd guests`, and the real name is `Guests Add guests`.
#:
#: Both names *look* grounded - they were read off the page - and both resolve
#: to nothing when a test asks for them. `tests/test_walkthrough_accessible_name.py`
#: checks this function against the browser's own answer on a local fixture, so
#: "the way a browser computes it" is asserted rather than claimed.
#:
#: Raw, so a JavaScript regex keeps its single backslashes.
_ACCESSIBLE_NAME_SCRIPT = r"""
  const nameSeparated = (el) => {
    const display = window.getComputedStyle(el).display;
    return display !== 'inline' && display !== 'contents';
  };
  const nameHidden = (el) => {
    if (el.getAttribute('aria-hidden') === 'true') return true;
    if (el.hasAttribute('hidden')) return true;
    const style = window.getComputedStyle(el);
    return style.display === 'none' || style.visibility === 'hidden';
  };
  // A control whose own `value` supplies its name. The type is checked FIRST,
  // so this can never read what somebody typed into a text field.
  const nameFromValue = (el) => {
    if ((el.tagName || '').toLowerCase() !== 'input') return '';
    const type = (el.getAttribute('type') || '').toLowerCase();
    if (['submit', 'button', 'reset'].includes(type)) return el.value || '';
    if (type === 'image') return el.getAttribute('alt') || '';
    return '';
  };
  const nameFromSubtree = (node, seen) => {
    if (node.nodeType === 3) return node.textContent || '';
    if (node.nodeType !== 1 || nameHidden(node)) return '';
    const inner = nameOfElement(node, seen, true);
    return nameSeparated(node) ? ' ' + inner + ' ' : inner;
  };
  // `nested` is false at the top of a lookup and true inside one: a textbox is
  // named by its label and never by the text around it, but a textbox reached
  // *through* a labelling subtree contributes its own name to that label.
  const nameOfElement = (el, seen, nested) => {
    if (!el || seen.has(el)) return '';
    seen.add(el);
    const tag = (el.tagName || '').toLowerCase();

    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      const joined = labelledBy.split(/\s+/)
        .map((id) => document.getElementById(id))
        .filter((target) => target)
        .map((target) => nameOfElement(target, seen, true))
        .join(' ')
        .replace(/\s+/g, ' ')
        .trim();
      if (joined) return joined;
    }
    const label = el.getAttribute('aria-label');
    if (label && label.trim()) return label.trim();

    if (tag === 'img') return el.getAttribute('alt') || '';
    const value = nameFromValue(el);
    if (value) return value;

    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      // A field takes no name from its own content, so the subtree walk below
      // must not reach it. Its label, placeholder or title, or nothing.
      if (nested) return '';
      if (el.id) {
        const forLabel = document.querySelector('label[for="' + CSS.escape(el.id) + '"]');
        const named = forLabel ? nameOfElement(forLabel, seen, true) : '';
        if (named.replace(/\s+/g, ' ').trim()) return named;
      }
      const wrapping = el.closest('label');
      if (wrapping) {
        const named = nameOfElement(wrapping, seen, true);
        if (named.replace(/\s+/g, ' ').trim()) return named;
      }
      const placeholder = el.getAttribute('placeholder');
      if (placeholder && placeholder.trim()) return placeholder.trim();
      const fieldTitle = el.getAttribute('title');
      return fieldTitle && fieldTitle.trim() ? fieldTitle.trim() : '';
    }

    const text = Array.from(el.childNodes)
      .map((child) => nameFromSubtree(child, seen))
      .join('');
    if (text.replace(/\s+/g, ' ').trim()) return text;
    const title = el.getAttribute('title');
    return title && title.trim() ? title.trim() : '';
  };
  const accessibleName = (el) => {
    if (!el || el.nodeType !== 1) return '';
    return nameOfElement(el, new Set(), false).replace(/\s+/g, ' ').trim();
  };
"""

#: Injected before page scripts. Reports role, accessible name and verb only —
#: never `value`, so a password cannot be observed even accidentally.
_OBSERVER_SCRIPT = (
    """
(() => {
  if (window.__walkthroughObserverInstalled) return;
  window.__walkthroughObserverInstalled = true;"""
    + _ACCESSIBLE_NAME_SCRIPT
    + """

  // Only these keys may be reported, and `e.key` reaches a payload for
  // nothing else. See REPORTABLE_KEYS in the Python module.
  const REPORTABLE_KEYS = new Set(['Enter', 'Escape']);

  // A per-element identity, so the recorder can tell that a `click` and the
  // `change` after it happened to the same control. A WeakMap rather than an
  // attribute: the page's DOM is observed, never modified. The value is a
  // counter, so it describes nothing about the element.
  let nextToken = 1;
  const tokens = new WeakMap();
  const tokenOf = (el) => {
    if (!el) return null;
    if (!tokens.has(el)) tokens.set(el, nextToken++);
    return tokens.get(el);
  };

  // Whether a tickable control ended up ticked. State, not content: the
  // capture contract has `check` and `uncheck` as separate verbs, so which one
  // happened has to be observable. This is the only property of a control that
  // is read, and a field's contents are never among them.
  const checkedOf = (el) => {
    if (!el || typeof el.checked !== 'boolean') return null;
    return el.checked;
  };

  const roleOf = (el) => {
    if (!el) return 'element';
    const explicit = el.getAttribute && el.getAttribute('role');
    if (explicit) return explicit;
    const tag = (el.tagName || '').toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button') return 'button';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'form') return 'form';
    if (tag === 'input') {
      const type = (el.getAttribute('type') || 'text').toLowerCase();
      if (type === 'submit' || type === 'button' || type === 'reset') return 'button';
      if (type === 'checkbox') return 'checkbox';
      if (type === 'radio') return 'radio';
      return 'textbox';
    }
    return tag || 'element';
  };

  const nameOf = (el) => {
    if (!el) return '';
    // A form's text content is every label inside it, which is how one real
    // capture named a form "checkbox 1 checkbox 2". Its own name is the only
    // honest answer, so the subtree is never read for one.
    if ((el.tagName || '').toLowerCase() === 'form') {
      const aria = el.getAttribute('aria-label');
      if (aria && aria.trim()) return aria.trim();
      const formName = el.getAttribute('name') || el.getAttribute('id');
      return formName && formName.trim() ? formName.trim() : 'form';
    }
    const computed = accessibleName(el);
    if (computed) return computed.slice(0, 120);
    const name = el.getAttribute && el.getAttribute('name');
    return name ? name : roleOf(el);
  };

  const interactive = (el) =>
    el && el.closest && el.closest('a, button, input, select, textarea, [role], form');

  // Warned about once, so a broken binding is visible instead of silent. The
  // payload is never logged: it would be the only place a control's contents
  // could leak, and nothing needs it to diagnose delivery.
  const warn = () => {
    if (window.__walkthroughWarned) return;
    window.__walkthroughWarned = true;
    console.warn('walkthrough recorder: an observation could not be delivered');
  };

  const report = (verb, el, key) => {
    // No interactive ancestor means the user clicked the page, not a control.
    // Reporting the raw target anyway is what recorded a click on role `html`
    // named by the page's inline JavaScript, which completeness then demanded
    // an action for. Nothing is a better answer than something invented.
    const target = interactive(el);
    if (!target) return;
    if (typeof window.__walkthroughAction !== 'function') {
      warn();
      return;
    }
    try {
      const delivered = window.__walkthroughAction({
        action: verb,
        role: roleOf(target),
        name: nameOf(target),
        selector: target.tagName ? target.tagName.toLowerCase() : null,
        token: tokenOf(target),
        checked: checkedOf(target),
        key: key || null,
      });
      // The binding returns a promise; a rejection would otherwise be silent.
      if (delivered && typeof delivered.catch === 'function') {
        delivered.catch(warn);
      }
    } catch (err) {
      warn();
    }
  };

  document.addEventListener('click', (e) => report('click', e.target), true);
  document.addEventListener('change', (e) => report('change', e.target), true);
  document.addEventListener('submit', (e) => report('submit', e.target), true);
  document.addEventListener('keydown', (e) => {
    if (!REPORTABLE_KEYS.has(e.key)) return;
    report('press', e.target, e.key);
  }, true);
})();
"""
)

#: Runs in the page to describe the current screen. Returns plain data.
_SCREEN_SCRIPT = (
    """
(() => {"""
    + _ACCESSIBLE_NAME_SCRIPT
    + """
  const visible = (el) => {
    if (!el) return false;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') return false;
    return !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
  };
  const clean = (value) => (value || '').replace(/\\s+/g, ' ').trim();

  // The conventional test-id attributes, in the order a tool should prefer
  // them. A page that sets one is telling automation exactly what to target.
  const testIdOf = (el) => {
    for (const attribute of ['data-testid', 'data-test-id', 'data-test']) {
      const value = clean(el.getAttribute(attribute));
      if (value) return value;
    }
    return null;
  };

  // An id is only worth recording when it will still be there next time.
  // Component frameworks mint ids like `:r3:`, `mui-4821` and 32-character
  // hex, and a locator built on one of those matches nothing on the next
  // render -- which is worse than having no locator, because it looks like a
  // grounded one. Anything that reads as generated is dropped.
  const GENERATED_ID = /^(:[\\w-]*:|[0-9]+$|.*[-_:][0-9a-f]{6,}$|[0-9a-f]{16,}$|.*[-_][0-9]{4,}$)/i;
  const stableIdOf = (el) => {
    const id = clean(el.getAttribute('id'));
    if (!id || id.length > 64) return null;
    return GENERATED_ID.test(id) ? null : id;
  };

  const headings = Array.from(document.querySelectorAll('h1, h2, h3, [role=heading]'))
    .filter(visible)
    .map((el) => clean(el.textContent))
    .filter((text) => text.length > 0)
    .slice(0, 40);

  const controls = [];
  for (const el of document.querySelectorAll('input, select, textarea, button, [role=button]')) {
    if (!visible(el)) continue;
    if ((el.getAttribute('type') || '').toLowerCase() === 'hidden') continue;
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    let role = el.getAttribute('role');
    if (!role) {
      if (tag === 'button' || ['submit', 'button', 'reset'].includes(type)) role = 'button';
      else if (tag === 'select') role = 'combobox';
      else if (type === 'checkbox') role = 'checkbox';
      else if (type === 'radio') role = 'radio';
      else role = 'textbox';
    }
    // The accessible name, not the element's text: see _ACCESSIBLE_NAME_SCRIPT.
    // A control described here under a name the computation would not produce
    // is a control no test can address, however faithfully it was read.
    let name = accessibleName(el);
    // Whether the name below is the one a browser would compute. The fallback
    // keeps an unlabelled control describable; it is NOT addressable by role
    // and name, and saying so is what stops a locator being written that
    // cannot match.
    const named = !!name;
    if (!name) name = clean(el.getAttribute('name'));
    if (!name) continue;
    controls.push({
      role: role,
      name: name,
      accessible_name: named,
      input_type: tag === 'input' ? (type || 'text') : null,
      required: el.required === true ? true : null,
      test_id: testIdOf(el),
      placeholder: clean(el.getAttribute('placeholder')) || null,
      dom_id: stableIdOf(el),
    });
    if (controls.length >= 80) break;
  }

  const links = [];
  for (const el of document.querySelectorAll('a[href]')) {
    if (!visible(el)) continue;
    const name = accessibleName(el);
    if (!name) continue;
    links.push({
      name: name,
      href: el.getAttribute('href'),
      test_id: testIdOf(el),
      dom_id: stableIdOf(el),
    });
    if (links.length >= 60) break;
  }

  return {
    title: clean(document.title),
    headings: headings,
    controls: controls,
    links: links,
    text: clean(document.body ? document.body.innerText : ''),
  };
})();
"""
)


class RecorderError(AppError):
    """The walkthrough could not be recorded."""

    code = "recorder_error"


@dataclass
class Recorder:
    """Records a human walkthrough of `start_url` as observations.

    Stateful by nature — it owns a browser — which is exactly why it lives
    outside `app/ingestion`. Its output is a plain capture file.
    """

    start_url: str
    headless: bool = False
    #: What the browser window measured once it was maximized, set by
    #: `start`. `None` before the browser is open; `skipped` for a headless
    #: run, where there is no window. Recorded so a capture says what size
    #: it was taken at.
    _window: WindowState | None = field(default=None, init=False, repr=False)
    observations: list[Observation] = field(default_factory=list)
    _page: "Page | None" = field(default=None, init=False, repr=False)
    _playwright: Any = field(default=None, init=False, repr=False)
    _browser: Any = field(default=None, init=False, repr=False)
    _last_url: str | None = field(default=None, init=False, repr=False)
    _last_action_index: int | None = field(default=None, init=False, repr=False)
    #: The observer's token for the element the last action happened to, so a
    #: `change` can be recognised as the same act as the `click` before it.
    #: `None` when the last report carried no token.
    _last_action_token: Any = field(default=None, init=False, repr=False)
    #: The key of the last `press`, so only the keystroke that can actually
    #: cause a submission is superseded by one.
    _last_action_key: str | None = field(default=None, init=False, repr=False)
    #: Indexes of observations that were an Enter press. An implicit
    #: submission has a synthetic click between the keystroke and the
    #: submission, so the keystroke has to stay recognisable one step back.
    _enter_presses: set[int] = field(default_factory=set, init=False, repr=False)
    #: Set when a navigation was recorded and the new screen is not described
    #: yet. Cleared by the next `poll`, so the screen is observed exactly once.
    _pending_screen: bool = field(default=False, init=False, repr=False)
    #: Set when an interaction may have changed what is on screen. Cleared by
    #: the next `poll`, which describes the screen again only if it differs.
    _pending_rescreen: bool = field(default=False, init=False, repr=False)
    #: Screen key -> a digest of the last state described for it, so an
    #: interaction that changed nothing visible records nothing.
    _screen_states: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    #: Screen key -> how many times it has been described again, for the bound.
    _rescreen_counts: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    @property
    def window_state(self) -> WindowState | None:
        """What the browser window measured once `start` had maximized it.

        `None` before the browser is open, and `None` again after a failed
        start - a recorder that could not maximize must not report a window
        state at all. `skipped` for a headless run, which is not `maximized`.
        """
        return self._window

    # --- the browser boundary --------------------------------------------------

    def start(self) -> None:
        """Launch Chromium, install the observer, and record the first screen."""
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RecorderError(
                "playwright is required to record a walkthrough. Install it with "
                '`pip install -e ".[walkthrough]"` and then '
                "`python -m playwright install chromium`.",
            ) from exc

        self._playwright = sync_playwright().start()
        try:
            # Window and viewport options come from `app.walkthrough.window`,
            # which is the only place that decides them: a bare
            # `launch(headless=...)` here is what made an operator click
            # maximize on every single session, and a second entry point could
            # reintroduce it. Headless is unchanged by both calls.
            self._browser = self._playwright.chromium.launch(
                **launch_options(headless=self.headless)
            )
            context = self._browser.new_context(**context_options(headless=self.headless))
            context.expose_binding(
                "__walkthroughAction", lambda _source, payload: self._on_action(payload)
            )
            context.add_init_script(_OBSERVER_SCRIPT)
            self._page = context.new_page()
            # **Before the opening navigation, and before the first screen.**
            # The operator must never be handed a window they would have to
            # resize, and `observe_screen` below must capture the page at its
            # final size - a first screen measured in a 1280px viewport would
            # describe a layout the operator never saw. Raises rather than
            # continuing if the window cannot be maximized.
            self._window = maximize_window(self._page, headless=self.headless)
            self._page.goto(self.start_url, wait_until="domcontentloaded")
        except WindowNotMaximizedError as exc:
            # Re-raised as the recorder's own error so a caller still handles
            # one type, with the window measurements kept: "not maximized" is
            # the actionable part and a generic "could not open the
            # application" would discard it.
            self.close()
            raise RecorderError(
                exc.message, details={**exc.details, "url": self.start_url}
            ) from exc
        except Exception as exc:
            self.close()
            raise RecorderError(
                "could not open the application in a browser",
                details={"url": self.start_url, "reason": type(exc).__name__},
            ) from exc

        self._last_url = self._page.url
        self.observe_screen()

        # Registered *after* the opening navigation and the first screen, so the
        # initial `goto` is not reported as a transition from nowhere.
        self._page.on("framenavigated", self._on_frame_navigated)
        # The observer warns through the console when a report cannot be
        # delivered. Forwarding only our own prefix keeps page content, and
        # anything a site logs, out of the operator's terminal.
        self._page.on("console", self._on_console)

    def close(self) -> None:
        """Shut the browser down. Safe to call twice."""
        for closer in (self._browser, self._playwright):
            if closer is None:
                continue
            try:
                closer.close() if closer is self._browser else closer.stop()
            except Exception:  # pragma: no cover - teardown is best effort
                # Playwright raises several unrelated types here, and the
                # browser may already be gone. Never fail a recording on
                # teardown, but do not swallow it silently either.
                logger.debug("could not shut down the browser cleanly", exc_info=True)
        self._browser = None
        self._playwright = None
        self._page = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # --- observing -------------------------------------------------------------

    def observe_screen(self, *, only_if_changed: bool = False) -> ScreenObservation | None:
        """Record what is currently on screen.

        Returns None when the page cannot be read — a navigation in flight, or
        a browser already closed — rather than aborting the recording.

        `only_if_changed` is how a re-description after an interaction differs
        from the first one: the described state is digested and compared with
        what this screen last looked like, and an identical state records
        nothing. Clicking a button that does nothing visible is therefore not a
        new screen, while one that reveals a field, opens a dialog or shows a
        validation error is.

        The digest covers everything a screen observation reports — title,
        headings, control identities, link names and visible text — because
        each of those *is* the state. Nothing is interpreted: there is no rule
        about what kind of change matters, which is what keeps this working on
        an application nobody has seen.
        """
        page = self._page
        if page is None:
            return None
        try:
            url = page.url
            described = page.evaluate(_SCREEN_SCRIPT)
        except Exception:
            # A navigation in flight, or a closed browser. Skipping one
            # observation is better than losing the whole walkthrough.
            logger.debug("could not describe the current screen", exc_info=True)
            return None

        key = screen_key_for(url)
        candidate = ScreenObservation(
            index=self._next_index(),
            url=url,
            screen_key=key,
            title=_text(described.get("title")),
            headings=[h for h in (_text(x) for x in described.get("headings") or []) if h],
            controls=[c for c in (_control(x) for x in described.get("controls") or []) if c],
            links=[link for link in (_link(x) for x in described.get("links") or []) if link],
            text=_capped(described.get("text")),
        )
        state = _state_digest(candidate)
        if only_if_changed:
            if self._screen_states.get(key) == state:
                # Nothing visible changed, so there is nothing to report. The
                # interaction that prompted this is already recorded.
                return None
            if self._rescreen_counts.get(key, 0) >= MAX_RESCREENS_PER_SCREEN:
                # The bound. Reported once per screen so a long recording on a
                # page that changes constantly is visible rather than silent.
                if self._rescreen_counts.get(key) == MAX_RESCREENS_PER_SCREEN:
                    logger.info(
                        "screen %r reached its re-observation limit of %d",
                        key,
                        MAX_RESCREENS_PER_SCREEN,
                    )
                    self._rescreen_counts[key] = MAX_RESCREENS_PER_SCREEN + 1
                return None
            self._rescreen_counts[key] = self._rescreen_counts.get(key, 0) + 1

        self._screen_states[key] = state
        self.observations.append(candidate)
        return candidate

    def pump(self, ms: int = DEFAULT_PUMP_MS) -> None:
        """Let Playwright deliver whatever the page has queued.

        **This is what makes recording work at all.** `playwright-python`'s sync
        API dispatches incoming protocol messages — exposed-binding calls and
        frame-navigation events — only while the caller is inside a Playwright
        API call. Blocking on `input()` starves that dispatcher, so every action
        the observer reports queues up and is never delivered. `wait_for_timeout`
        is a real Playwright call, so a loop that calls it repeatedly is what
        keeps observations flowing.
        """
        page = self._page
        if page is None:
            return
        try:
            page.wait_for_timeout(ms)
        except Exception:
            # A closed browser, usually. Recording is over; not an error.
            logger.debug("could not pump the browser event loop", exc_info=True)

    def poll(self) -> None:
        """Record a navigation if the URL has moved since the last look.

        Belt and braces alongside `framenavigated`: both funnel into
        `_record_navigation`, which ignores a URL it has already seen, so
        whichever notices first wins and the other is a no-op. Polling also
        covers a transition no event reported — a redirect during startup, say.

        Describing the new screen is deferred to here rather than done inside the
        navigation event, because `framenavigated` fires before the new document
        is necessarily ready to describe.
        """
        page = self._page
        if page is None:
            return
        try:
            current = page.url
        except Exception:
            logger.debug("could not read the current url", exc_info=True)
            return

        self._record_navigation(current)
        if self._pending_screen:
            # A navigation: a new screen, described unconditionally. Clears any
            # pending re-description, because the screen it referred to is gone.
            self._pending_screen = False
            self._pending_rescreen = False
            self.observe_screen()
        elif self._pending_rescreen:
            # An interaction with no navigation. Described again only if the
            # state actually moved — see `observe_screen`.
            self._pending_rescreen = False
            self.observe_screen(only_if_changed=True)

    def _current_url(self) -> str:
        """The page's URL right now, not the last one a poll happened to see.

        Read live so an action is attributed to the screen it was performed on.
        Message ordering makes this exact rather than approximate: a binding call
        emitted before a navigation is dispatched before the navigation event
        that updates the frame's URL, so a click that *causes* a navigation is
        still recorded against the screen it was clicked on.
        """
        page = self._page
        if page is not None:
            try:
                return page.url
            except Exception:
                logger.debug("could not read the current url", exc_info=True)
        return self._last_url or self.start_url

    def _on_console(self, message: Any) -> None:
        """Surface the observer's own warnings, and nothing else."""
        text = getattr(message, "text", None)
        if isinstance(text, str) and text.startswith(_CONSOLE_PREFIX):
            logger.warning("%s", text)

    def _on_frame_navigated(self, frame: Any) -> None:
        """Playwright's own navigation signal, for the main frame only.

        An iframe navigating is not a screen change, and treating it as one
        would invent transitions the user never made.
        """
        if getattr(frame, "parent_frame", None) is not None:
            return
        url = getattr(frame, "url", None)
        self._record_navigation(url if isinstance(url, str) else self._current_url())

    def _record_navigation(self, current: str | None) -> None:
        """Append one navigation, unless this URL is already the current one."""
        if not current or current == self._last_url:
            return

        previous = self._last_url or self.start_url
        self.observations.append(
            NavigationObservation(
                index=self._next_index(),
                from_url=previous,
                to_url=current,
                from_screen_key=screen_key_for(previous),
                to_screen_key=screen_key_for(current),
                # Only when an action was genuinely seen just before.
                trigger_index=self._last_action_index,
            )
        )
        self._last_url = current
        self._last_action_index = None
        # Described on the next poll, once the document has settled.
        self._pending_screen = True

    def _on_action(self, payload: Any) -> None:
        """Record one DOM action reported by the observer script.

        The trusted boundary: every report crosses it, so the rules about what
        counts as an interaction are enforced here rather than only in the
        injected script. That is also what makes them testable, since no
        browser runs in the test suite.
        """
        if not isinstance(payload, dict):
            return
        name = _text(payload.get("name"))
        role = _text(payload.get("role")) or "element"
        verb, discarded = _verb_for(payload, role=role)
        if verb is None or not name or _is_junk_target(verb, role):
            # The reason only — never the payload, which is the one thing that
            # could carry what somebody typed, or the page text a junk target's
            # accessible name turns out to be.
            logger.warning(
                "discarded an observation report with %s",
                discarded
                or ("no accessible name" if not name else f"a non-interactive {role} target"),
            )
            return

        token = payload.get("token")
        # A committed value supersedes the click that opened the control, and a
        # submission supersedes the keystroke that triggered it. Retroactive
        # rather than predictive: the superseded report is already recorded, and
        # is withdrawn only once the report that replaces it actually arrives,
        # so a click with no `change` after it is never lost.
        for _ in range(self._withdrawn_by(verb, token=token, role=role, name=name)):
            withdrawn = self.observations.pop()
            self._enter_presses.discard(withdrawn.index)

        url = self._current_url()
        observation = ActionObservation(
            # Read after the pop, so withdrawing a report leaves the indexes
            # contiguous and the capture's ordering contract intact.
            index=self._next_index(),
            url=url,
            screen_key=screen_key_for(url),
            action=verb,  # type: ignore[arg-type]
            target=ActionTarget(role=role, name=name, selector=_text(payload.get("selector"))),
        )
        self.observations.append(observation)
        # What the user just did may have changed the screen without moving off
        # it. The next poll finds out; it costs nothing when it did not.
        self._pending_rescreen = True
        self._last_action_index = observation.index
        self._last_action_token = token
        self._last_action_key = _text(payload.get("key")) if verb == "press" else None
        if verb == "press" and self._last_action_key == SUBMIT_KEY:
            self._enter_presses.add(observation.index)

    def _withdrawn_by(self, verb: str, *, token: Any, role: str, name: str) -> int:
        """How many trailing observations `verb` replaces, because they are one act.

        One act reaches the observer as several DOM events. Ticking a checkbox
        fires `click` then `change`. Submitting a form by pressing Enter fires
        `keydown`, then a **synthetic `click` the browser dispatches on the
        form's default button**, then `submit` — four reports, one of which
        asserts a button click that never happened. Recorded as they arrive, the
        real capture carried 18 clicks beside 18 fills on one textbox: 140
        interaction observations for 45 distinct interactions, every one of
        which `app.flow.completeness` then requires a citation for.

        Withdrawal is retroactive and strictly local: only observations at the
        *end* of the list are eligible, so anything in between — another
        control, a navigation, a screen — means the reports are separate acts
        and all are kept. Conservative by design, because recording a redundant
        interaction is a smaller error than losing a real one.

        Returns 0, 1 or 2.
        """
        previous = self._trailing_action(1)
        if previous is None:
            return 0

        if verb == "submit":
            # Implicit submission, in the two shapes a browser produces it.
            # Enter only: `Escape` dismisses and never submits, so a submission
            # after one is a separate act.
            before = self._trailing_action(2)
            if (
                previous.action == "click"
                and previous.target.role == _DEFAULT_SUBMIT_ROLE
                and before is not None
                and before.action == "press"
                and before.index in self._enter_presses
            ):
                # keystroke + the browser's synthetic button click.
                return 2
            if previous.action == "press" and previous.index in self._enter_presses:
                # The same act where no synthetic click was dispatched.
                return 1
            # A button the user really clicked, which really submitted a form:
            # two acts, and the click is the one every test of that button needs.
            return 0

        if verb not in _COMMIT_VERBS or previous.action != "click":
            return 0
        if token is not None and self._last_action_token is not None:
            return 1 if token == self._last_action_token else 0
        # No token: an older observer, or a report that could not be matched to
        # an element. The control's own identity is what is left.
        return 1 if (role, name) == (previous.target.role, previous.target.name) else 0

    def _trailing_action(self, position: int) -> ActionObservation | None:
        """The `position`-from-last observation, when it is an action.

        `None` when the list is shorter than that, or when the observation there
        is a screen or a navigation — either of which ends an act.
        """
        if len(self.observations) < position:
            return None
        candidate = self.observations[-position]
        return candidate if isinstance(candidate, ActionObservation) else None

    def _next_index(self) -> int:
        return len(self.observations)

    # --- output ----------------------------------------------------------------

    def capture(self, *, metadata: dict[str, Any] | None = None) -> WalkthroughCapture:
        """The recording as a validated capture.

        Raises `RecorderError` when nothing was observed, so an empty file is
        never written.
        """
        if not self.observations:
            raise RecorderError(
                "nothing was observed during the walkthrough",
                details={"url": self.start_url},
            )
        return WalkthroughCapture(
            start_url=self.start_url,
            observations=list(self.observations),
            metadata={"recorder": "playwright-chromium", **(metadata or {})},
        )

    def write(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        """Write the capture as JSON and return where it went."""
        capture = self.capture(metadata=metadata)
        target = Path(path)
        if target.parent != Path():
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(capture.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target


def _verb_for(payload: dict[str, Any], *, role: str) -> tuple[str | None, str]:
    """The capture verb one report means, or `(None, reason)` to discard it.

    `(verb, "")` on success. The reason is for the log and names only the shape
    of the problem, never any part of the payload.
    """
    event = str(payload.get("action") or "")
    if event == "press":
        key = _text(payload.get("key"))
        if key not in REPORTABLE_KEYS:
            # Enforced here as well as in the observer: this is the boundary a
            # report has to cross, so an allowlist kept only in the injected
            # script would be a convention rather than a guarantee.
            return None, "an unreportable key"
        return "press", ""
    if event == "change":
        verb = _CHANGE_VERBS.get(role.lower(), "fill")
        if verb in _CHECK_VERBS and payload.get("checked") is False:
            return "uncheck", ""
        return verb, ""
    verb = _EVENT_VERBS.get(event)
    return (verb, "") if verb is not None else (None, "an unknown action")


def _is_junk_target(verb: str, role: str) -> bool:
    """Whether this target is page furniture rather than a control.

    A form is the one role that is both: `submit` on it is the act of
    submitting, while a click on its padding is a click on the page. So the
    verb decides, and every legitimate submission survives.
    """
    role = role.lower()
    if role == "form":
        return verb != "submit"
    return role in _STRUCTURAL_ROLES


def _state_digest(observation: ScreenObservation) -> str:
    """A digest of everything a screen observation reports.

    Used only in memory, to tell "the screen changed" from "it did not". It is
    never persisted and never reaches a segment, so it carries no exposure of
    its own beyond what the observation already does.

    Built from the described state rather than from a rule about which parts
    matter: a revealed control shows up in the controls, a dialog in the
    headings and text, a validation message in the text. Deciding which of
    those counts as a real change would be a judgement about a particular
    application, and this must work on one nobody has seen.
    """
    parts = [
        observation.title or "",
        "\u001f".join(observation.headings),
        "\u001f".join(f"{c.role}:{c.name}" for c in observation.controls),
        "\u001f".join(link.name for link in observation.links),
        observation.text or "",
    ]
    return hashlib.sha256("\u001e".join(parts).encode("utf-8")).hexdigest()


def _text(value: Any) -> str | None:
    """A page string, collapsed, or None when it is absent or blank."""
    if not isinstance(value, str):
        return None
    collapsed = " ".join(value.split())
    return collapsed or None


def _capped(value: Any) -> str | None:
    text = _text(value)
    if text is None:
        return None
    return text[:MAX_CAPTURED_TEXT_CHARS]


def _control(raw: Any) -> Control | None:
    """One described control, or None when the page gave nothing usable."""
    if not isinstance(raw, dict):
        return None
    name = _text(raw.get("name"))
    role = _text(raw.get("role"))
    if not name or not role:
        return None
    required = raw.get("required")
    return Control(
        role=role,
        name=name,
        input_type=_text(raw.get("input_type")),
        required=True if required is True else None,
        accessible_name=False if raw.get("accessible_name") is False else None,
        # The locator grounds the in-page script reads. Carried through here or
        # they reach the browser and stop: the script computed them, this
        # builder decides what survives, and a field it does not name is
        # silently dropped however faithfully it was observed.
        test_id=_text(raw.get("test_id")),
        placeholder=_text(raw.get("placeholder")),
        dom_id=_text(raw.get("dom_id")),
    )


def _link(raw: Any) -> Link | None:
    if not isinstance(raw, dict):
        return None
    name = _text(raw.get("name"))
    if not name:
        return None
    href = raw.get("href")
    return Link(
        name=name,
        href=href if isinstance(href, str) else None,
        test_id=_text(raw.get("test_id")),
        dom_id=_text(raw.get("dom_id")),
    )
