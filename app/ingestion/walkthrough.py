"""Walkthrough capture contracts and rendering (M2).

A live browser walkthrough cannot be an `InputAdapter`: adapters are pure
functions of bytes, and driving a browser is interactive, stateful and needs
Playwright. The capability is therefore split in two, and **this module is the
seam**:

    recorder (Playwright, separate)  ->  capture JSON  ->  WalkthroughAdapter

Everything here is pure Python — no Playwright, no browser, no network, no
database — so the whole ingestion half is testable from a saved capture file
with no browser installed anywhere.

**Three kinds of observation** describe a walkthrough completely: a `screen`
(what the user is looking at), an `action` (what they did), and a
`navigation` (where it took them). `index` fixes the order, and a navigation's
`trigger_index` points back at the action that caused it.

**Rendering is deterministic.** `render_observation` turns an observation into
one sentence-shaped claim by template, never by a model: segmentation and
`source_refs` must not depend on an LLM, and the same capture must always
produce byte-identical segments.

## Privacy

The contracts **cannot carry a secret**, by construction rather than by
filtering:

* No model has a field for a typed value. `fill` records *that* a field was
  filled, never *what* was typed, so a password or token has nowhere to live.
* There is no field for cookies, `localStorage`, request headers or auth
  tokens, so none can be persisted.
* Every model forbids unknown keys (`ContractModel`), so a recorder that tried
  to add `{"value": "hunter2"}` is rejected at parse time rather than quietly
  carried into the database.
* **Every URL is sanitised on the way in** — see `safe_url`. This was the hole
  in the claim above: a form submitted with `method="get"` puts the fields it
  collected into the query string, so a live recording against a generic form
  captured a passphrase in clear text in a screen's `url` and a navigation's
  `to_url`, and `observation_metadata` wrote it into every persisted segment's
  metadata. A query string is also where an OAuth `code`, a reset `token` and a
  session id travel, and a fragment is where the implicit flow puts an
  `access_token`. The query, any path parameter and any non-route fragment are
  therefore dropped from every URL field the contracts hold, including a link's
  `href`. Because the rule lives in the models, it applies to a capture file
  recorded before it existed as well as to a new recording.

`ScreenObservation.text` is the page's *visible* text, which is the same
exposure as a screenshot or a pasted document, and it is the caller's job not
to walk through a page displaying a live credential. Rendering caps it at
`MAX_RENDERED_TEXT_CHARS`; the untruncated value stays in the uploaded capture
file and never reaches a segment.
"""

import re
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, StrictBool, field_validator, model_validator

from app.schemas.common import ContractModel, NonEmptyStr

#: Bumped when the capture shape changes, so a stored segment can be traced
#: back to the recorder that produced it.
CAPTURE_VERSION = 1

#: Filename convention the recorder writes and the adapter recognises.
WALKTHROUGH_SUFFIX = ".walkthrough.json"

#: Visible page text is truncated to this in the rendered claim. The full
#: value remains in the capture file.
MAX_RENDERED_TEXT_CHARS = 400

#: What a user can do to a control. `fill` deliberately carries no value.
ActionVerb = Literal["click", "fill", "select", "check", "uncheck", "submit", "press"]

_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
_HEX = re.compile(r"^[0-9a-f]{12,}$", re.IGNORECASE)
_DIGITS = re.compile(r"^\d+$")
#: Path segments that identify a *record* rather than a route. Replaced so two
#: visits to the same logical screen share one key.
_ID_PLACEHOLDER = "{id}"


def _is_identifier_segment(segment: str) -> bool:
    """Whether a path segment names a record rather than a route.

    Numeric ids, UUIDs and long hex digests only. Deliberately conservative:
    over-normalising would merge genuinely different screens, which is worse
    than leaving two keys for one screen.
    """
    return bool(_DIGITS.match(segment) or _UUID.match(segment) or _HEX.match(segment))


def screen_key_for(url: str) -> str:
    """A stable identity for the screen a URL addresses.

    Path only — query strings and fragments are dropped, because `?tab=2` is
    the same screen — lowercased, with record identifiers masked so
    `/users/123/edit` and `/users/456/edit` are one screen. The root path is
    `home`.

    Used for metadata and for linking navigation to screens; it never becomes
    a `Flow` screen_id, which the model still mints itself.
    """
    path = urlsplit(url.strip()).path or "/"
    segments = [s for s in path.split("/") if s]
    if not segments:
        return "home"
    masked = [_ID_PLACEHOLDER if _is_identifier_segment(s) else s.lower() for s in segments]
    return "/".join(masked)


def url_path_for(url: str) -> str:
    """The path shown in a rendered claim, e.g. `/login`."""
    return urlsplit(url.strip()).path or "/"


#: A fragment beginning like this addresses a route rather than a position on
#: the current screen. Mirrored by `app.flow.completeness`, which reads the
#: route back out to tell two screens of one SPA apart.
_ROUTE_FRAGMENT_PREFIXES = ("/", "!/")

#: Separates a path parameter from the path, as `;jsessionid=...` does. Dropped
#: with the query string, and for the same reason.
_PATH_PARAMETER = ";"


def safe_url(url: str) -> str:
    """`url` with everything that could carry a credential removed.

    **This is what makes this module's privacy claim true of URLs.** No model
    has a field for a typed value, but a form submitted with `method="get"`
    puts every field it collected into the query string and the browser then
    navigates there — so a live recording captured a passphrase in clear text,
    in a screen's `url` and a navigation's `to_url`, and
    `observation_metadata` wrote it to every persisted segment's metadata.

    A query string is also where the web puts an OAuth `code`, a password-reset
    `token`, a session id and a search term, and a URL fragment is where the
    OAuth implicit flow puts an `access_token`. None of it is filtered by
    pattern — guessing which parameter is secret is exactly the kind of
    filtering this module's Privacy note refuses — so the whole query is
    dropped, along with any path parameter and any fragment that is not a
    route.

    **Nothing that was ever read is lost.** `screen_key_for` and
    `url_path_for` both discard the query already, and the only other consumer,
    `app.flow.completeness.canonical_screen_identity`, reads the host, the path
    and a *route* fragment — all of which are kept. A route fragment survives
    because without it an SPA's `#/settings/profile` and `#/settings/billing`
    cannot be told apart.

    Idempotent, and total: a value this cannot parse as a URL is returned
    unchanged rather than emptied, because a recorder reporting something
    unexpected must not fail a whole recording.
    """
    candidate = url.strip()
    try:
        parts = urlsplit(candidate)
    except ValueError:  # pragma: no cover - defensive
        return candidate
    if parts.scheme and not parts.netloc:
        # An opaque scheme — `about:blank`, `mailto:`, `javascript:` — has no
        # path to keep and nothing to rebuild from.
        return candidate

    fragment = parts.fragment.strip()
    keep = fragment if fragment.startswith(_ROUTE_FRAGMENT_PREFIXES) else ""
    path = (parts.path or "").split(_PATH_PARAMETER, 1)[0]

    if parts.netloc:
        prefix = f"{parts.scheme}://{parts.netloc}" if parts.scheme else f"//{parts.netloc}"
        rebuilt = f"{prefix}{path or '/'}"
    else:
        # A relative reference, which is what a link's `href` usually is. It
        # carries a query exactly as an absolute URL does, so it gets the same
        # treatment; anything unparseable has no query and is unchanged by it.
        rebuilt = path
    return f"{rebuilt}#{keep}" if keep else rebuilt


def _safe_url_field(value: str) -> str:
    """Field validator body, shared by every URL a capture records."""
    return safe_url(value) if isinstance(value, str) else value


def _safe_optional_url_field(value: str | None) -> str | None:
    return safe_url(value) if isinstance(value, str) else value


class Control(ContractModel):
    """A form field, button or other interactive control on a screen.

    Carries no value — see this module's Privacy note.

    **The locator facts, and why these three.** `role` and `name` make the
    strongest locator there is, and a test generated from a capture should use
    it wherever it exists. It does not always exist: a control whose accessible
    name is empty, or is only its own type, cannot be addressed that way at
    all, and before these fields such a control simply had no locator and the
    step did not resolve. `test_id`, `placeholder` and `dom_id` are the
    next-best grounds, in that order, and each is *static markup the
    application's authors wrote* — never anything a user typed. The privacy
    position is therefore unchanged: there is still no field here in which a
    password could live.

    All three are optional and default to `None`, so a capture recorded before
    they existed parses unchanged and simply offers fewer strategies.
    """

    role: NonEmptyStr = Field(description="ARIA role, e.g. textbox, button, checkbox.")
    name: NonEmptyStr = Field(description="Accessible name, e.g. 'Email'.")
    input_type: NonEmptyStr | None = Field(
        default=None, description="HTML input type, e.g. email, password. Never a value."
    )
    required: StrictBool | None = None
    #: Whether `name` is the control's **accessible** name, as a browser
    #: computes it, or a fallback the recorder used so the control could still
    #: be described. Only an accessible name can be located by role and name;
    #: `None` means a capture recorded before the distinction existed, and is
    #: read as "accessible" so those captures resolve exactly as they did.
    accessible_name: StrictBool | None = None
    test_id: NonEmptyStr | None = Field(
        default=None,
        description="data-testid / data-test-id / data-test, when the page sets one.",
    )
    placeholder: NonEmptyStr | None = Field(
        default=None,
        description="The placeholder attribute: static markup, never a typed value.",
    )
    dom_id: NonEmptyStr | None = Field(
        default=None,
        description="The element's id, when it looks stable rather than generated.",
    )


class Link(ContractModel):
    """A link on a screen, and what a test could address it by.

    `test_id` and `dom_id` are here for the same reason they are on `Control`:
    a link whose accessible name is generic ("here", "more") cannot be targeted
    by name, and before these were recorded such a link had no locator at all.
    Both are static markup; neither can carry a typed value.
    """

    name: NonEmptyStr
    href: str | None = None
    test_id: NonEmptyStr | None = None
    dom_id: NonEmptyStr | None = None

    _safe_href = field_validator("href")(_safe_optional_url_field)


class ActionTarget(ContractModel):
    """What an action was performed on. Carries no value."""

    role: NonEmptyStr
    name: NonEmptyStr
    selector: str | None = Field(
        default=None, description="Locator for later reuse. Never a value or a credential."
    )


class _Observation(ContractModel):
    index: int = Field(ge=0, description="Position in the walkthrough, from 0.")


class ScreenObservation(_Observation):
    """What the user is looking at."""

    kind: Literal["screen"] = "screen"
    url: NonEmptyStr
    screen_key: NonEmptyStr
    title: NonEmptyStr | None = None
    headings: list[NonEmptyStr] = Field(default_factory=list)
    controls: list[Control] = Field(default_factory=list)
    links: list[Link] = Field(default_factory=list)
    text: str | None = Field(default=None, description="Visible page text. Never input values.")

    _safe_url = field_validator("url")(_safe_url_field)


class ActionObservation(_Observation):
    """What the user did. Records the target, never the value typed."""

    kind: Literal["action"] = "action"
    url: NonEmptyStr
    screen_key: NonEmptyStr
    action: ActionVerb
    target: ActionTarget

    _safe_url = field_validator("url")(_safe_url_field)


class NavigationObservation(_Observation):
    """Where an action took the user."""

    kind: Literal["navigation"] = "navigation"
    from_url: NonEmptyStr
    to_url: NonEmptyStr
    from_screen_key: NonEmptyStr
    to_screen_key: NonEmptyStr
    trigger_index: int | None = Field(
        default=None, ge=0, description="Index of the action that caused this, when known."
    )

    _safe_from = field_validator("from_url")(_safe_url_field)
    _safe_to = field_validator("to_url")(_safe_url_field)


Observation = Annotated[
    ScreenObservation | ActionObservation | NavigationObservation,
    Field(discriminator="kind"),
]


class WalkthroughCapture(ContractModel):
    """One recorded walkthrough, as written to `*.walkthrough.json`."""

    capture_version: Literal[1] = CAPTURE_VERSION
    start_url: NonEmptyStr
    observations: list[Observation] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    _safe_start_url = field_validator("start_url")(_safe_url_field)

    @model_validator(mode="after")
    def _check_ordering_and_references(self) -> Self:
        problems: list[str] = []
        expected = list(range(len(self.observations)))
        actual = [o.index for o in self.observations]
        if actual != expected:
            problems.append(f"observation indexes must be {expected}, got {actual}")

        known = set(actual)
        for observation in self.observations:
            if isinstance(observation, NavigationObservation):
                trigger = observation.trigger_index
                if trigger is not None and trigger not in known:
                    problems.append(
                        f"navigation[{observation.index}].trigger_index {trigger} "
                        "does not match any observation"
                    )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def counts(self) -> dict[str, int]:
        """Observation counts by kind, for document metadata."""
        counts = {"screen": 0, "action": 0, "navigation": 0}
        for observation in self.observations:
            counts[observation.kind] += 1
        return counts


# --- rendering ------------------------------------------------------------------


def _screen_label(screen_key: str, title: str | None) -> str:
    return title if title else screen_key


def _describe_control(control: Control) -> str:
    """`Email (email, required)` — identity and shape, never a value."""
    attributes = [a for a in (control.input_type, "required" if control.required else None) if a]
    return f"{control.name} ({', '.join(attributes)})" if attributes else control.name


def _truncate(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= MAX_RENDERED_TEXT_CHARS:
        return collapsed
    return collapsed[:MAX_RENDERED_TEXT_CHARS].rstrip() + "..."


def render_screen(observation: ScreenObservation) -> str:
    label = _screen_label(observation.screen_key, observation.title)
    parts = [f'Screen "{label}" at {url_path_for(observation.url)}.']

    if observation.headings:
        parts.append(f"Headings: {', '.join(observation.headings)}.")

    fields = [c for c in observation.controls if c.role != "button"]
    buttons = [c for c in observation.controls if c.role == "button"]
    if fields:
        parts.append(f"Fields: {', '.join(_describe_control(c) for c in fields)}.")
    if buttons:
        parts.append(f"Buttons: {', '.join(c.name for c in buttons)}.")
    if observation.links:
        parts.append(f"Links: {', '.join(link.name for link in observation.links)}.")
    if observation.text and observation.text.strip():
        parts.append(f"Visible text: {_truncate(observation.text)}")

    return " ".join(parts)


def render_action(observation: ActionObservation) -> str:
    label = _screen_label(observation.screen_key, None)
    target = observation.target
    verb = {
        "click": "clicks",
        "fill": "fills in",
        "select": "selects a value in",
        "check": "checks",
        "uncheck": "unchecks",
        "submit": "submits",
        "press": "presses",
    }[observation.action]
    return f'On screen "{label}" the user {verb} the "{target.name}" {target.role}.'


def render_navigation(observation: NavigationObservation) -> str:
    return (
        f'Screen "{observation.from_screen_key}" navigates to screen '
        f'"{observation.to_screen_key}" at {url_path_for(observation.to_url)}.'
    )


def render_observation(observation: Observation) -> str:
    """One observation as one deterministic, citable claim."""
    if isinstance(observation, ScreenObservation):
        return render_screen(observation)
    if isinstance(observation, ActionObservation):
        return render_action(observation)
    return render_navigation(observation)


def observation_metadata(observation: Observation) -> dict[str, Any]:
    """The block metadata for one observation.

    IDs, roles, names and URLs only — the same things the rendered claim
    already states. Never a value.

    A screen entry names its controls as well as counting them, so a
    consumer can check a specific control was represented rather than only
    comparing totals. `app.flow.completeness` is the consumer; the keys are
    mirrored there rather than imported, and a test pins them together.
    """
    common: dict[str, Any] = {
        "input_format": "walkthrough",
        "capture_version": CAPTURE_VERSION,
        "observation_index": observation.index,
        "observation_kind": observation.kind,
    }
    if isinstance(observation, ScreenObservation):
        return {
            **common,
            "url": observation.url,
            "screen_key": observation.screen_key,
            "control_count": len(observation.controls),
            # Identity only, so a consumer can say *which* control it was.
            # `input_type` and `required` are deliberately left out: they
            # describe the control's shape, which the rendered claim already
            # states, and nothing needs them to match a control to a claim.
            # Addressable links, in their own key. **Not folded into
            # `controls`**: `app.flow.completeness` reads that list to require
            # a reconstructed element per observed control, and a screen's
            # links are not controls in that sense.
            "links": [
                {
                    "role": "link",
                    "name": link.name,
                    **({"test_id": link.test_id} if link.test_id else {}),
                    **({"dom_id": link.dom_id} if link.dom_id else {}),
                }
                for link in observation.links
            ],
            "controls": [
                {
                    "role": control.role,
                    "name": control.name,
                    # **Which control carries a secret, recorded.** It used to
                    # be left out as a mere shape fact, and that held while
                    # nothing read it. `app.testgen.phase2.authentication`
                    # reads it to tell a case that *performs* a sign-in from
                    # one that presupposes a session - the distinction a
                    # keyword over the case's prose could not make, and whose
                    # absence refused a working test for saying "sign in".
                    **({"input_type": control.input_type} if control.input_type else {}),
                    **({"accessible_name": False} if control.accessible_name is False else {}),
                    # The locator grounds, where the page offered them. Omitted
                    # rather than written as null, so a capture recorded before
                    # they existed and one whose page sets none are identical
                    # here -- neither offers the strategy, and nothing should
                    # have to tell those apart.
                    **({"test_id": control.test_id} if control.test_id else {}),
                    **({"placeholder": control.placeholder} if control.placeholder else {}),
                    **({"dom_id": control.dom_id} if control.dom_id else {}),
                }
                for control in observation.controls
            ],
        }
    if isinstance(observation, ActionObservation):
        return {
            **common,
            "url": observation.url,
            "screen_key": observation.screen_key,
            "action": observation.action,
            "target_role": observation.target.role,
            "target_name": observation.target.name,
        }
    return {
        **common,
        "url": observation.to_url,
        "screen_key": observation.to_screen_key,
        "from_screen_key": observation.from_screen_key,
        "trigger_index": observation.trigger_index,
    }
