"""What the approved artifacts know: URLs, controls, destinations.

The resolution layer. Everything a conversion needs that is not in the
canonical case itself comes from here, and everything here comes from a
segment the ingestion wrote or an element a reviewer approved. There is no
inference: a lookup either finds evidence and returns it with the segment ids
that carry it, or returns nothing and the caller reports what is missing.

**One index, four modalities.** What differs between a Playwright walkthrough,
a text specification, a PDF and a transcript is only *where* the executable
detail lives, so it is all read through the same two objects:

* `EvidenceIndex` - the capture's own structure. `app.ingestion.walkthrough`
  preserves `url`, `screen_key`, a screen's `controls` and an action's
  `target_role`/`target_name` in `SourceSegment.metadata`, so a walkthrough's
  URLs and controls are *read*. Prose has none of that, and its URLs and CSS
  selectors are read out of segment text only where an author wrote them.
* `LocatorIndex` - the controls one case may target, nearest scope first. Built
  from the approved flow's elements (label, type, citations - signed off by a
  reviewer) **and** the capture's observations, so a prose source with an
  approved flow still resolves targets, and a capture control no flow element
  happens to cite is still reachable.

Two refusals in here matter more than anything it returns:

* a control whose accessible name is only its own type (a `link` named "link",
  which is what a recorder writes when a page gives an element no name) is not
  a target. A locator built from it would look grounded and match nothing.
* a label matching two different controls resolves to neither. Filling the
  wrong box is worse than reporting that the case has to say which one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.evidence.modality import (
    OBSERVED_MODALITIES,
    EvidenceModality,
    modality_of,
    segment_metadata,
    weakest,
)
from app.flow.completeness import canonical_screen_key
from app.schemas.flow import Flow, Screen
from app.schemas.source import SourceSegment
from app.testgen.phase2.capabilities import LocatorSyntax

__all__ = [
    "ELEMENT_ROLES",
    "EvidenceIndex",
    "Locator",
    "LocatorIndex",
    "Target",
    "match_key",
]

#: Strongest-first ordering of the modalities, for the one question
#: `app.evidence.modality.weakest` does not answer: which of several available
#: warrants is the *best*. Derived from the enum's own declaration order, so a
#: new modality cannot be forgotten here.
_RANK_OF: Mapping[EvidenceModality, int] = {
    modality: rank for rank, modality in enumerate(EvidenceModality)
}

#: A flow element's `element_type` is free-form (`text_input`, `dropdown`, ...)
#: because the reconstruction describes applications, not ARIA. This normalises
#: it to a role, and only when the capture recorded no role for that control.
#: A type outside this table yields no target: a guessed role is a guessed
#: selector. Extending the table is how a new control vocabulary is supported.
ELEMENT_ROLES: Mapping[str, str] = {
    "text_input": "textbox",
    "textbox": "textbox",
    "text": "textbox",
    "text_area": "textbox",
    "textarea": "textbox",
    "email_input": "textbox",
    "email": "textbox",
    "password_input": "textbox",
    "password": "textbox",
    "number_input": "textbox",
    "number": "textbox",
    # The reconstruction writes this spelling too, and a type the table does
    # not know yields no target at all - so a numeric field was unlocatable
    # purely for being called `numeric_input` rather than `number_input`.
    "numeric_input": "textbox",
    "date_input": "textbox",
    "search_input": "searchbox",
    "search": "searchbox",
    "button": "button",
    "submit": "button",
    "submit_button": "button",
    "link": "link",
    "anchor": "link",
    "checkbox": "checkbox",
    "radio": "radio",
    "radio_button": "radio",
    "dropdown": "combobox",
    "select": "combobox",
    "combobox": "combobox",
    "listbox": "listbox",
    "region": "region",
    "dialog": "dialog",
    "modal": "dialog",
    "heading": "heading",
    "image": "img",
    "img": "img",
    "table": "table",
    "tab": "tab",
    # **Container, status and read-only display types are deliberately
    # absent**, and the omission is load-bearing.
    #
    # A document reconstruction writes `list`, `checklist`, `timeline`,
    # `status_indicator`, `form_section`, `display` and `text_display`, and
    # mapping each onto the ARIA role its words suggest was tried: 16 of
    # ParcelPilot's 54 unexecutable cases declared such an element, so the
    # locators appeared and eight cases moved out of blocked. The reason it was
    # withdrawn is the one `test_a_declared_element_no_locator_can_address_says_which_it_is`
    # already records: a canonical "Click available slots list" then became
    # `click role=list[name="available slots"]`, which clicks the `<ul>` rather
    # than the slot inside it. It runs, it passes, and it selects nothing.
    #
    # Refusing the *click* while keeping the *read* was tried too, by naming
    # the container roles as non-actionable. It collides with `region`, which
    # this table maps deliberately and which an existing case clicks. So the
    # locator is not offered at all, which is what the diagnostic then says:
    # `LocatorIndex.unlocatable` names the element and its kind, so a reader is
    # told the flow does name the target and what about it cannot be addressed.
    #
    # What would make these executable is an element whose evidence identifies
    # the *item*, not the container - which is a reconstruction change, not a
    # conversion one.
}

#: Accessible names that name a *kind* of control rather than a control.
GENERIC_NAMES = frozenset(
    {
        "link",
        "button",
        "textbox",
        "text",
        "input",
        "field",
        "element",
        "region",
        "image",
        "img",
        "combobox",
        "checkbox",
        "radio",
        "select",
        "dropdown",
        "label",
        "form",
        "icon",
    }
)

#: A word boundary, named rather than inlined so the pattern that uses it
#: reads as a pattern -- and because an earlier edit of this file turned a
#: literal backslash-b into an actual backspace byte, which `re` accepts
#: and which matches nothing.
_WORD_BOUNDARY = "\\b"

#: A literal URL written into evidence.
URL = re.compile(r"https?://[^\s,;)\"'\]]+")

#: A path, for an outcome that names one ("/login", "/orders/new").
PATH = re.compile(r"(?<![\w.])/[A-Za-z0-9][A-Za-z0-9\-._~/]*")

#: A CSS selector written verbatim into a specification. Conservative on
#: purpose: an id, a class, or an attribute selector, optionally tag-qualified.
#: A specification that merely *names* a field ("the Email field") matches
#: nothing here, which is the point - a label is not a locator.
CSS_SELECTOR = re.compile(
    r"""(?:^|[\s(])(
        \#[A-Za-z][\w-]*
      | \.[A-Za-z][\w-]*
      | [a-z]+\[[^\]]+\]
      | \[[a-z-]+=["'][^"']+["']\]
    )(?=$|[\s),.])""",
    re.VERBOSE,
)


#: Separators an identifier uses where a label uses a space. Folded so the
#: canonical target `add-to-cart-link` and the recorded control `Add to cart`
#: reduce to comparable keys - without it the declared target matched nothing
#: and a substring search found `cart` inside it.
_SEPARATORS = re.compile(r"[-_./\\+]+")


def match_key(name: str) -> str:
    """A control name reduced to what a step's prose or a target would say.

    Lowercased, separators and whitespace collapsed to single spaces, and the
    trailing colon a recorder keeps from a form label dropped: a case writes
    "the Country field", the capture recorded `Country:`, and they are the same
    control. An identifier-shaped target reduces the same way, which is what
    lets `contact-email-txt` and `Contact Email:` meet.
    """
    folded = _SEPARATORS.sub(" ", name.strip())
    return " ".join(folded.rstrip(":").split()).lower()


def _phrase(key: str) -> re.Pattern[str]:
    """`key` as a whole phrase, so `cart` does not match inside `cartography`."""
    return re.compile(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])")


def _escape_attribute(value: str) -> str:
    """A value safe inside a double-quoted CSS attribute selector."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


#: Words a target uses to say what *kind* of control it means, and the ARIA
#: roles each one admits. Consulted only when a target names a kind: a target
#: that names none is matched on its words alone, exactly as before.
_KIND_ROLES: Mapping[str, frozenset[str]] = {
    "input": frozenset({"textbox", "searchbox", "combobox", "spinbutton"}),
    "field": frozenset({"textbox", "searchbox", "combobox", "spinbutton"}),
    "textbox": frozenset({"textbox", "searchbox"}),
    "textarea": frozenset({"textbox"}),
    "box": frozenset({"textbox", "searchbox", "combobox", "checkbox"}),
    "button": frozenset({"button"}),
    "btn": frozenset({"button"}),
    "link": frozenset({"link"}),
    "anchor": frozenset({"link"}),
    "checkbox": frozenset({"checkbox"}),
    "radio": frozenset({"radio"}),
    "dropdown": frozenset({"combobox", "listbox"}),
    "select": frozenset({"combobox", "listbox"}),
    "combobox": frozenset({"combobox"}),
    "tab": frozenset({"tab"}),
    "dialog": frozenset({"dialog"}),
    "modal": frozenset({"dialog"}),
}


def _named_kind(text: str) -> frozenset[str] | None:
    """The roles a target's own words admit, or None when it names no kind.

    Only the **last** kind word counts, because that is the head of the phrase:
    "the Name field in the order dialog" is a field, not a dialog. A target
    naming two kinds in the head position is not disambiguated here - it simply
    takes the last one, which is the ordinary reading of English.
    """
    found: frozenset[str] | None = None
    for word in re.findall(r"[a-z]+", text.lower()):
        admits = _KIND_ROLES.get(word)
        if admits is not None:
            found = admits
    return found


def is_locatable(role: str, name: str) -> bool:
    """Whether a role and a name really identify a control."""
    key = match_key(name)
    if not role.strip() or not key:
        return False
    return key != role.strip().lower() and key not in GENERIC_NAMES


@dataclass(frozen=True)
class Locator:
    """A control the evidence identifies, and the segments that identify it.

    Carries the *facts* - a role and an accessible name, or a CSS selector a
    source stated - and renders them through a runner's `LocatorSyntax`, so
    the same resolution serves a runner that spells targets differently.
    """

    role: str = ""
    name: str = ""
    css: str = ""
    #: `data-testid` and friends, read off the recorded control. The one ground
    #: an application's own authors put there *for* automation.
    test_id: str = ""
    #: The placeholder attribute. Static markup, never a typed value.
    placeholder: str = ""
    #: The element's own id, recorded only when it reads as stable rather than
    #: minted by a component framework - see the recorder's `stableIdOf`.
    dom_id: str = ""
    #: The DOM input type the browser reported for this control, where it has
    #: one. Carried so `app.testgen.phase2.authentication` can tell a control
    #: that holds a secret from one that holds an address, which is what
    #: distinguishes a case performing a sign-in from one presupposing a
    #: session. Never used to build a selector.
    input_type: str = ""
    #: Whether `name` is the control's accessible name. False means the
    #: recorder fell back to an HTML attribute, which `role=...[name=...]`
    #: does not match - so that strategy is skipped rather than written and
    #: left to miss.
    accessible_name: bool = True
    refs: tuple[str, ...] = ()
    #: What **kind** of evidence this locator rests on, decided once in
    #: `app.evidence.modality` and carried from here to the report.
    #:
    #: Defaults to `INFERRED` because that is the only safe default: a locator
    #: constructed without saying where it came from has not been shown to
    #: describe anything a browser rendered. Before this field existed, a role
    #: chosen from a flow element's declared *type* produced a `Locator`
    #: identical in every respect to one read off a recorded DOM control, so
    #: `role=textbox[name="Tracking number"]` read as an observed fact whether
    #: it came from a capture or from a sentence in a PDF.
    modality: EvidenceModality = EvidenceModality.INFERRED

    @property
    def key(self) -> str:
        return match_key(self.name)

    @property
    def observed(self) -> bool:
        """Whether a browser is known to have answered to this locator.

        The question a claim about the *application* needs answered. A
        document-specified or inferred locator may still be the right target -
        it is how a specification-sourced suite runs at all - but it is not
        evidence that the control exists, and nothing may report it as such.
        """
        return self.modality in OBSERVED_MODALITIES

    @property
    def strategy(self) -> str:
        """Which ground this locator would be rendered from. Names the facts only."""
        if self.accessible_name and is_locatable(self.role, self.name):
            return "role_name"
        if self.test_id:
            return "test_id"
        if self.placeholder:
            return "placeholder"
        if self.dom_id:
            return "dom_id"
        if self.css:
            return "css"
        return "none"

    def render(self, syntax: LocatorSyntax) -> str | None:
        """This control as a selector, by strongest available strategy.

        **The order is the brief's, and it is an order of stability.** An
        accessible role and name survive a restyle, a rebuild and a framework
        upgrade, because they are what the control *is* to anyone using it. A
        test id survives all but a deliberate rename. A placeholder survives a
        restyle. An id survives only if it was written by hand. A CSS path
        survives nothing in particular, which is why an author has to have
        stated it before it is used at all.

        Each strategy is emitted only from a fact that was **recorded**, so a
        selector this returns describes something a browser answered to. A
        locator with none of them renders nothing, and the step is reported
        unresolved rather than given a selector that would match whatever
        happens to be first on the page.
        """
        # 1. Accessible role and name.
        if self.accessible_name and is_locatable(self.role, self.name):
            rendered = syntax.for_role_name(self.role, self.name)
            if rendered is not None:
                return rendered

        if not syntax.accepts_css:
            # A runner that takes neither role-name nor CSS resolves nothing,
            # which is the honest answer rather than a string it cannot parse.
            return None

        # 2. A test id the application published for automation. Playwright
        #    parses `data-testid=` as a selector engine of its own.
        if self.test_id:
            return f"data-testid={self.test_id}"

        # 3. A placeholder, as an attribute selector - the stable spelling of
        #    `get_by_placeholder` in a selector string.
        if self.placeholder:
            return f'[placeholder="{_escape_attribute(self.placeholder)}"]'

        # 4. The element's own id.
        if self.dom_id:
            return f"#{self.dom_id}"

        # 5. A CSS selector an author stated outright. Last, because it is the
        #    most brittle and the least likely to still mean what it meant.
        if self.css:
            return self.css
        return None

    def describe(self) -> str:
        if self.accessible_name and is_locatable(self.role, self.name):
            return f'{self.role} "{self.name}"'
        for label, value in (
            ("test id", self.test_id),
            ("placeholder", self.placeholder),
            ("id", self.dom_id),
        ):
            if value:
                return f"{label} {value!r}"
        return self.css or f'{self.role} "{self.name}"'


@dataclass(frozen=True)
class Target:
    """A resolved target: the selector string plus its evidence."""

    selector: str
    refs: tuple[str, ...]
    locator: Locator


@dataclass
class EvidenceIndex:
    """Executable detail read off the segments the artifacts cite."""

    by_id: Mapping[str, SourceSegment] = field(default_factory=dict)
    #: Observed screen key, as recorded -> (url, evidencing segment ids). Raw
    #: rather than canonical, because this is also how an outcome names a
    #: destination ("navigates to index.html").
    screen_urls: Mapping[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    #: Lowercased accessible name -> locator, across the whole capture.
    controls: Mapping[str, Locator] = field(default_factory=dict)
    #: Segment id -> the controls that segment recorded, for screen scoping.
    controls_by_segment: Mapping[str, tuple[Locator, ...]] = field(default_factory=dict)
    #: Observed screen key -> the controls recorded **on that screen**.
    #:
    #: **The view `controls` cannot provide.** `controls` is keyed by name
    #: across the whole capture, so it answers "was a control of this name ever
    #: seen" and not "was it seen here". An application with a "Sign in" link on
    #: the landing page and a "Sign in" button on the form has one entry there,
    #: and reading a screen's element through it imported the other screen's
    #: control - which is how a screen with exactly one "Sign in" acquired two.
    controls_by_screen_key: Mapping[str, tuple[Locator, ...]] = field(default_factory=dict)

    @classmethod
    def from_segments(cls, segments: Iterable[SourceSegment]) -> EvidenceIndex:
        by_id: dict[str, SourceSegment] = {}
        screen_urls: dict[str, tuple[str, tuple[str, ...]]] = {}
        controls: dict[str, Locator] = {}
        controls_by_segment: dict[str, tuple[Locator, ...]] = {}
        controls_by_screen_key: dict[str, list[Locator]] = {}

        for segment in segments:
            by_id[segment.segment_id] = segment
            metadata = segment_metadata(segment)

            url = metadata.get("url")
            screen_key = metadata.get("screen_key")
            if isinstance(url, str) and url and isinstance(screen_key, str) and screen_key:
                existing = screen_urls.get(screen_key)
                refs = (*(existing[1] if existing else ()), segment.segment_id)
                screen_urls[screen_key] = (existing[0] if existing else url, refs)

            here: list[Locator] = []
            # One decision, for this whole segment: `modality_of` reads the
            # metadata the ingestion adapters write and nothing else, so a
            # control's warrant cannot differ between the index and the report.
            modality = modality_of(segment)
            for observed in _observed_controls(metadata, segment.text):
                locator = Locator(
                    role=observed.role,
                    name=observed.name,
                    test_id=observed.test_id,
                    placeholder=observed.placeholder,
                    dom_id=observed.dom_id,
                    accessible_name=observed.accessible_name,
                    input_type=observed.input_type,
                    refs=(segment.segment_id,),
                    modality=modality,
                )
                # **Addressable by *any* recorded ground, not only by name.**
                # Before the capture recorded test ids and placeholders, a
                # control whose accessible name was empty or merely its own
                # type ("link" named `link`) was dropped here, because the one
                # strategy available could not express it. Now it is kept when
                # some other fact can: the gate is "can a selector be written
                # for this at all", which is what `strategy` answers.
                if locator.strategy == "none":
                    continue
                here.append(locator)
                indexed = _index_keys(locator)
                if not indexed:
                    # Locatable but unnameable: a control with a selector and
                    # nothing a case could call it. Kept in this segment's list,
                    # where a screen-scoped lookup still reaches it, and given no
                    # global key - inventing one would be inventing a name.
                    continue
                primary, *aliases = indexed
                known = controls.get(primary)
                controls[primary] = (
                    locator
                    if known is None
                    else Locator(
                        role=known.role,
                        name=known.name,
                        test_id=known.test_id or locator.test_id,
                        placeholder=known.placeholder or locator.placeholder,
                        dom_id=known.dom_id or locator.dom_id,
                        accessible_name=known.accessible_name and locator.accessible_name,
                        refs=(*known.refs, segment.segment_id),
                        # Two segments naming one control: the claim is only as
                        # grounded as its weaker warrant.
                        modality=weakest(known.modality, modality),
                    )
                )
                # **An alias never overwrites or merges into an existing entry.**
                # A test id that happens to fold to the same key as a different
                # control's accessible name would otherwise produce one locator
                # claiming that control's role and name with this one's test id -
                # a target assembled from two elements, which is worse than
                # having no alias at all. First writer wins; a colliding alias is
                # simply not offered, and the case has to name the control.
                for alias in aliases:
                    controls.setdefault(alias, locator)
            if here:
                controls_by_segment[segment.segment_id] = tuple(here)
                if isinstance(screen_key, str) and screen_key:
                    # The screen the browser said it was on when it recorded
                    # these. Not derived from the flow, which may name its
                    # screens differently: this is the capture's own key, and
                    # `_screen_controls` reaches it through the segments a flow
                    # screen cites.
                    controls_by_screen_key.setdefault(screen_key, []).extend(here)

        return cls(
            by_id=by_id,
            screen_urls=screen_urls,
            controls=controls,
            controls_by_segment=controls_by_segment,
            controls_by_screen_key={
                key: tuple(found) for key, found in controls_by_screen_key.items()
            },
        )

    def segments_for(self, refs: Iterable[Any]) -> list[SourceSegment]:
        """The cited segments that this project actually holds, in order."""
        found = []
        for ref in refs:
            segment = self.by_id.get(getattr(ref, "segment_id", ref))
            if segment is not None:
                found.append(segment)
        return found

    def literal_url(self, segments: Sequence[SourceSegment]) -> tuple[str, tuple[str, ...]] | None:
        """The first URL literally written in these segments, with its source."""
        for segment in segments:
            match = URL.search(segment.text)
            if match:
                return match.group().rstrip(".,;"), (segment.segment_id,)
        return None

    def literal_selector(self, segments: Sequence[SourceSegment]) -> Locator | None:
        """A CSS selector literally written in these segments, with its source."""
        for segment in segments:
            match = CSS_SELECTOR.search(segment.text)
            if match:
                # A selector a *document* states is document-specified: an
                # author wrote `#quote-form`, no browser confirmed it resolves.
                return Locator(
                    css=match.group(1),
                    refs=(segment.segment_id,),
                    modality=modality_of(segment),
                )
        return None

    def url_for_screen_key(self, key: str) -> tuple[str, tuple[str, ...]] | None:
        """The recorded URL for an observed screen key, URL variants folded."""
        direct = self.screen_urls.get(key)
        if direct is not None:
            return direct
        wanted = canonical_screen_key(key)
        for recorded, value in self.screen_urls.items():
            if canonical_screen_key(recorded) == wanted:
                return value
        return None

    def screen_key_of(self, segment_id: str) -> str | None:
        segment = self.by_id.get(segment_id)
        metadata = segment_metadata(segment) if segment is not None else {}
        key = metadata.get("screen_key")
        return canonical_screen_key(key) if isinstance(key, str) and key else None

    def destination_in(self, text: str) -> tuple[str, tuple[str, ...]] | None:
        """The place this text names, when the evidence supports it.

        Three sources, most explicit first: a URL written in the text, an
        observed screen key the text names outright, or a path. A screen key
        only counts when the URL recorded for it actually contains that key -
        an observed screen called `home` served at `/` is a label, not a URL
        fragment, and asserting the location contains "home" would assert
        something the application never shows.
        """
        match = URL.search(text)
        if match:
            return match.group().rstrip(".,;"), ()

        for key in sorted(self.screen_urls, key=len, reverse=True):
            if key.lower() not in text.lower():
                continue
            url, refs = self.screen_urls[key]
            if key.lower() in url.lower():
                return key, refs

        path = PATH.search(text)
        if path:
            # **Strip the sentence's punctuation, as the URL branch above
            # does.** `PATH` has to allow a dot so `/index.html` survives, and
            # that also swallows the full stop ending the sentence it was read
            # from: a path lifted out of "...the Shorts path /shorts/eGs6beEw1BE."
            # became the assertion `url_contains "/shorts/eGs6beEw1BE."`, which
            # no address can satisfy. A test that cannot pass is worse than one
            # that was never emitted, because it reports the application as
            # broken.
            trimmed = path.group().rstrip(".,;:!?")
            if trimmed:
                return trimmed, ()
        return None

    def observed_phrase_in(self, text: str) -> tuple[str, tuple[str, ...]] | None:
        """The longest recorded control name `text` contains, and its evidence.

        **What rescues an unquoted outcome.** A claim about rendered text needs
        a literal to look for, and until now only a *quoted* one counted. Real
        generators write "The screen title or content indicates Subscriptions"
        with no quotation marks, and the conversion had nothing to assert even
        though the capture recorded a control named exactly "Subscriptions".

        The literal returned is the *recording's* spelling, never the
        sentence's, so the assertion checks a string a browser was observed to
        render rather than one a model wrote. That is also why this searches
        only recorded control names: anything found here came out of a DOM.

        Longest first, so "Clear all watch history" wins over "Clear". Matched
        on word boundaries and only at three characters or more - a two-letter
        name appears inside ordinary words and would ground a claim on a
        coincidence.
        """
        haystack = text.lower()
        best: Locator | None = None
        for locator in self.controls.values():
            name = locator.name.strip()
            if len(name) < 3:
                continue
            pattern = _WORD_BOUNDARY + re.escape(name.lower()) + _WORD_BOUNDARY
            if not re.search(pattern, haystack):
                continue
            if best is None or len(name) > len(best.name):
                best = locator
        if best is None:
            return None
        return best.name, best.refs

    def text_modality(self, literal: str, segments: Sequence[SourceSegment]) -> EvidenceModality:
        """The strongest warrant these segments give for `literal` being shown.

        **The distinction that cost five cases.** A quoted literal in an
        expected result was treated as displayed text wherever it appeared. For
        a walkthrough that is sound: the capture recorded what the page
        rendered, so finding the string in a recorded segment is evidence the
        application displays it. For a specification it is not: the string is
        a quote of the *document*, and `text_contains "fresh quote and"` then
        asserts a fragment of a sentence as though it were a label.

        Returns `BROWSER_OBSERVED` only when a recorded segment contains the
        literal, `DOCUMENT_SPECIFIED` when only a document does, and `INFERRED`
        when no cited segment contains it at all - in which case the value was
        read out of the case's own prose and nothing grounds it.
        """
        wanted = literal.strip().lower()
        if not wanted:
            return EvidenceModality.INFERRED
        found: list[EvidenceModality] = [
            modality_of(segment) for segment in segments if wanted in segment.text.lower()
        ]
        if not found:
            return EvidenceModality.INFERRED
        # `weakest` takes the *weaker*; here the question is the best warrant
        # available, so take the strongest instead.
        return min(found, key=lambda modality: _RANK_OF[modality])

    def displays_text(self, literal: str, segments: Sequence[SourceSegment]) -> bool:
        """Whether a browser was observed rendering `literal`.

        The gate for any claim about what the application *shows*. False for a
        specification, however plainly it states the string, which is correct:
        a document says what should be rendered, not what is.
        """
        return self.text_modality(literal, segments) in OBSERVED_MODALITIES


@dataclass(frozen=True)
class _ObservedControl:
    """Everything one recorded control offers a locator, as read from metadata."""

    role: str = ""
    name: str = ""
    test_id: str = ""
    placeholder: str = ""
    dom_id: str = ""
    #: Defaults true, so a capture recorded before the flag existed resolves
    #: exactly as it did. Only an explicit `false` turns the strategy off.
    accessible_name: bool = True
    #: The DOM input type the browser reported - `password`, `email`, `text`.
    #: Empty for a control that has none, such as a link or a button.
    input_type: str = ""


def _text_field(control: Mapping[str, Any], key: str) -> str:
    value = control.get(key)
    return value.strip() if isinstance(value, str) else ""


#: `Name (type, required)` inside the renderer's own `Fields:` list. Anchored
#: on that list so a parenthesis anywhere else in a screen's text cannot be
#: read as a control's type.
_RENDERED_FIELDS = re.compile(r"(?:^|\. )Fields: (?P<fields>.+?)(?:\.(?: |$)|$)")
_RENDERED_FIELD = re.compile(r"(?P<name>[^,(]+?) \((?P<type>[a-z_]+)(?:, [^)]*)?\)")


def _rendered_input_types(text: str) -> dict[str, str]:
    """Lowercased control name -> input type, read from the rendered claim."""
    match = _RENDERED_FIELDS.search(text or "")
    if match is None:
        return {}
    return {
        found.group("name").strip().lower(): found.group("type")
        for found in _RENDERED_FIELD.finditer(match.group("fields"))
    }


def _observed_controls(metadata: Mapping[str, Any], text: str = "") -> list[_ObservedControl]:
    """The controls a walkthrough observation recorded, with every ground.

    A capture written before the locator grounds existed simply has none of
    them, and the control is still read for its role and name exactly as
    before.
    """
    found: list[_ObservedControl] = []
    # **Compatibility, not a guess.** A capture written before `input_type`
    # was recorded carries it only in the rendered claim, which
    # `app.ingestion.walkthrough.render_screen` wrote in a format this project
    # owns. Reading it back is reading our own output; nothing is inferred
    # from prose the application wrote.
    rendered_types = _rendered_input_types(text)

    listed = metadata.get("controls")
    if isinstance(listed, list):
        for control in listed:
            if not isinstance(control, dict):
                continue
            observed = _ObservedControl(
                role=_text_field(control, "role"),
                name=_text_field(control, "name"),
                test_id=_text_field(control, "test_id"),
                placeholder=_text_field(control, "placeholder"),
                dom_id=_text_field(control, "dom_id"),
                accessible_name=control.get("accessible_name") is not False,
                input_type=_text_field(control, "input_type")
                or rendered_types.get(_text_field(control, "name").lower(), ""),
            )
            if observed.role and observed.name:
                found.append(observed)

    # A screen's links. Addressable whether or not the walkthrough clicked
    # them: a generated case may click one the operator never did, and the
    # recording is just as good evidence that it is there.
    listed_links = metadata.get("links")
    if isinstance(listed_links, list):
        for link in listed_links:
            if not isinstance(link, dict):
                continue
            observed = _ObservedControl(
                role=_text_field(link, "role") or "link",
                name=_text_field(link, "name"),
                test_id=_text_field(link, "test_id"),
                dom_id=_text_field(link, "dom_id"),
            )
            if observed.name:
                found.append(observed)

    role, name = metadata.get("target_role"), metadata.get("target_name")
    if isinstance(role, str) and isinstance(name, str) and role and name:
        found.append(_ObservedControl(role=role, name=name))
    return found


def _index_keys(locator: Locator) -> list[str]:
    """Every name a case might use to refer to this control.

    The accessible name first, and then **the test id** — which is what makes a
    generator's symbolic target resolvable. A suite written against a recording
    refers to a control as `search-input` or `shorts_nav`; `match_key` folds
    separators and case, so a recorded `data-testid="search-input"` is reached
    by exactly that word. Nothing is invented: the key only exists because the
    page published it, and a symbolic name matching nothing recorded still
    resolves to nothing.
    """
    keys: list[str] = []
    # The name is a key whether or not it is *accessible*: a case refers to a
    # control by what it is called, and an unlabelled `<input name="q">` is
    # still "q" to whoever wrote the case. What the accessibility of the name
    # decides is how the control is *located*, not how it is referred to.
    if is_locatable(locator.role, locator.name):
        keys.append(locator.key)
    # The placeholder is included because it is what a *user* sees in the box,
    # so it is what a case written from a screenshot or a recording calls it.
    for alternative in (locator.test_id, locator.dom_id, locator.placeholder):
        if not alternative:
            continue
        folded = match_key(alternative)
        if folded and folded not in keys:
            keys.append(folded)
    return keys


@dataclass(frozen=True)
class LocatorIndex:
    """The controls one case may target, nearest scope first.

    `scoped` is what the case's own flow screen and its evidence describe;
    `wider` is the rest of the application, searched only when the screen's own
    controls do not name what a step refers to. The scope matters: "Send
    message" is a different button on a contact screen and in a cart's modal,
    and the canonical case says which screen it runs on.
    """

    scoped: tuple[Locator, ...] = ()
    wider: tuple[Locator, ...] = ()
    #: The case's own screen's `element_id` -> that element's control, keyed
    #: both verbatim and by `match_key`. A canonical `target` is a *declared*
    #: name for a control, and the generator writes it from the approved flow,
    #: so an element ID is the one route that identifies a control exactly
    #: rather than by comparing text. Scoped to one screen on purpose: two
    #: screens may declare the same element ID, and the case says which screen
    #: it runs on.
    elements: Mapping[str, Locator] = field(default_factory=dict)
    #: The case's own screen's `element_id` -> why that element yields no
    #: target, for the elements the flow *does* declare and this index still
    #: could not locate. Kept so an unresolved target can be reported as what
    #: it is - a control the flow names in a kind no locator can address -
    #: rather than as a name nothing recognises, which is what the diagnostic
    #: used to say and which sent a reader looking for a missing element.
    unlocatable: Mapping[str, str] = field(default_factory=dict)
    #: `element_id` -> the screen that declares it, for every element the flow
    #: declares **somewhere other than** this case's own screen.
    #:
    #: The distinction this exists to report. A target that resolves nowhere is
    #: one of two very different faults, and they are owed to different people:
    #: the flow declares that element on another screen and the *case names the
    #: wrong screen*, or the flow does not declare it at all and the
    #: *generator wrote a target the approved flow does not have*. Reporting
    #: both as "not a control the flow names" sent a reader looking for missing
    #: evidence in the one case where the evidence was never missing.
    elsewhere: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def build(cls, screen: Screen | None, flow: Flow, evidence: EvidenceIndex) -> LocatorIndex:
        scoped: list[Locator] = []
        wider: list[Locator] = []
        elements: dict[str, Locator] = {}
        unlocatable: dict[str, str] = {}
        here = screen.screen_id if screen is not None else None
        # **Keyed by label as well as by element id.** A step's `target` is
        # normally a control's *name*, not its id, so an index keyed only by id
        # answered "the flow declares this nowhere" about a control another
        # screen declares plainly - which sent a reader looking for missing
        # evidence where the only problem was the screen.
        elsewhere: dict[str, str] = {}
        for other in flow.screens:
            if other.screen_id == here:
                continue
            for element in other.elements:
                elsewhere.setdefault(element.element_id, other.screen_id)
                label = match_key(element.label)
                if label:
                    elsewhere.setdefault(label, other.screen_id)

        if screen is not None:
            for element in screen.elements:
                for locator in _screen_controls(screen, evidence):
                    if locator.key == match_key(element.label):
                        elements[element.element_id] = locator
                        elements[match_key(element.element_id)] = locator
                        break
            for element in screen.elements:
                if element.element_id in elements:
                    continue
                reason = _why_unlocatable(element, evidence)
                if reason:
                    unlocatable[element.element_id] = reason
                    unlocatable[match_key(element.element_id)] = reason

        for candidate in flow.screens:
            into = scoped if screen is not None and candidate is screen else wider
            into.extend(_screen_controls(candidate, evidence))

        if screen is not None:
            wanted = canonical_screen_key(screen.screen_id)
            for segment_id, controls in evidence.controls_by_segment.items():
                if evidence.screen_key_of(segment_id) == wanted:
                    scoped.extend(controls)

        wider.extend(evidence.controls.values())
        return cls(
            scoped=_dedup(scoped),
            wider=_dedup(wider),
            elements=elements,
            unlocatable=unlocatable,
            elsewhere=elsewhere,
        )

    def declared_on_another_screen(self, target: str) -> str | None:
        """The screen that declares `target`, when this case's screen does not.

        `None` means the approved flow declares no such element anywhere - so
        the target came from the generator rather than from the flow, which is
        a different fault from a case pointed at the wrong screen.
        """
        if target in self.elements:
            return None
        return self.elsewhere.get(target) or self.elsewhere.get(match_key(target))

    def why_unlocatable(self, target: str) -> str:
        """Why a target the case's screen declares still yields no locator.

        Empty when the screen declares no such element - which is a different
        answer, and the caller says so differently.
        """
        return self.unlocatable.get(target) or self.unlocatable.get(match_key(target)) or ""

    def declared(self, target: str, *, scoped_only: bool = False) -> tuple[Locator | None, bool]:
        """The control a canonical `steps[].target` names, if it resolves.

        Three routes, exact before approximate, and no prose reading at all:

        1. the target **is** an element ID the case's own screen declares, in
           which case it identifies that element's control outright. This is
           what a generated target normally is, and the route that was missing;
        2. the target is a control's accessible name, exactly;
        3. the target *contains* a control's name as a whole phrase - "the Name
           field in the order dialog" - and exactly one control's name is the
           longest such phrase.

        Returns `(None, True)` when more than one distinct control answers, and
        `(None, False)` when none does. Never a different control because one
        was easier to find: the caller reports an unresolved target instead,
        which is the whole point of the canonical field being a description.

        `scoped_only` restricts every route to **this screen's** controls. A
        *step* is performed on a screen, and resolving its target from another
        screen's observation is how a step came to act on a control the case
        could not reach. The wider group is still built, and
        `declared_on_another_screen` still reads it - to say which screen does
        declare the name, which is a diagnosis rather than a resolution.
        """
        wanted = match_key(target)
        if not wanted:
            return None, False

        found = self.elements.get(target) or self.elements.get(wanted)
        if found is not None:
            return found, False

        groups = (self.scoped,) if scoped_only else (self.scoped, self.wider)
        for group in groups:
            exact = {locator.describe(): locator for locator in group if locator.key == wanted}
            if len(exact) == 1:
                return next(iter(exact.values())), False
            if len(exact) > 1:
                return None, True

        # **Only here.** A declared `target` is a noun phrase, so a kind word
        # in it describes the control. An *action* is a sentence opening with a
        # verb, and "Select the Email" would read "select" as a kind and refuse
        # the textbox it means - which is why `in_prose` passes no kind.
        return self._longest_phrase_in(wanted, kind=_named_kind(wanted), scoped_only=scoped_only)

    def _longest_phrase_in(
        self, text: str, *, kind: frozenset[str] | None = None, scoped_only: bool = False
    ) -> tuple[Locator | None, bool]:
        """The control whose name is the longest whole phrase inside `text`.

        Specificity first, then proximity. Within one scope the longest name
        wins, which is what tells `Add to cart` from `Cart` when a screen has
        both - comparing them is the whole point, and the old rule could not,
        because it stopped at the first name it found rather than the longest.

        Between scopes the case's own screen wins unless the wider one is
        *strictly* more specific. That keeps the scoping that tells a `Send`
        button on one screen from a `Send` link on another: the case says which
        screen it runs on, and an equally specific name elsewhere is not a
        reason to doubt it.

        Ambiguity is reported, never broken arbitrarily: two distinct controls
        answering to the same longest name in the same scope is the `.first`
        guess this refuses to make.
        """
        best: tuple[int, dict[str, Locator]] = (0, {})
        # `scoped_only` leaves the wider group out entirely: a *step* is
        # performed on a screen, and a control on a screen the case cannot
        # reach must not answer for it however specific its name is.
        for group in (self.scoped,) if scoped_only else (self.scoped, self.wider):
            length, matched = 0, {}
            for locator in group:
                if not locator.key or len(locator.key) < length:
                    continue
                if not _phrase(locator.key).search(text):
                    continue
                # **The qualifier is not noise.** A phrase match ignores the
                # words it did not match, and those are often exactly what
                # tells two controls apart: `search-input` folds to "search
                # input", "search" is a whole phrase inside it, and the
                # `Search` *button* wins over the `Search products` *textbox*.
                # The case then clicks the button, passes, and tests nothing -
                # which is worse than not resolving, because nothing reports
                # it. Where the target names a kind of control, the match has
                # to be that kind.
                if kind is not None and locator.role not in kind:
                    continue
                if len(locator.key) > length:
                    length, matched = len(locator.key), {}
                matched.setdefault(locator.describe(), locator)
            if matched and length > best[0]:
                best = (length, matched)

        _, found = best
        if len(found) > 1:
            return None, True
        if found:
            return next(iter(found.values())), False
        return None, False

    def in_prose(self, text: str) -> tuple[Locator | None, bool]:
        """The control this step's wording names, and whether it was ambiguous.

        The longest control name appearing in the text as a whole phrase, taken
        across **both** scopes so specificity wins before proximity: "Contact
        Email" beats "Email", and "Add to cart" beats "Cart" even when only the
        shorter one is on the case's own screen.

        **Never an arbitrary pick.** Two *different* controls can share one
        accessible name - a "Log in" button and a "Log in" link, say - and
        returning whichever came first would be the `.first` guess that makes a
        test pass against the wrong element. When the best match is shared,
        this reports the ambiguity instead, and the caller refuses the step
        naming both candidates.

        Scoping has not been dropped: `scoped` is listed first, so a tie
        between two equally specific names is broken by the case's own screen.
        What changed is that a *less* specific name no longer wins for being
        nearer, which is the coincidence that exported a click on the wrong
        link.
        """
        return self._longest_phrase_in(match_key(text))

    def named(self, label: str) -> tuple[Locator | None, bool]:
        """The control a form field's label names, and whether it was ambiguous.

        Exact first, then the label as a whole word inside a recorded name, so
        `Card` finds `Credit card:` while `Name` does not find `Username:`.
        """
        wanted = match_key(label)
        if not wanted:
            return None, False
        for group in (self.scoped, self.wider):
            exact = [locator for locator in group if locator.key == wanted]
            if exact:
                return exact[0], False
            word = re.compile(rf"\b{re.escape(wanted)}\b")
            partial = {locator.describe(): locator for locator in group if word.search(locator.key)}
            if len(partial) == 1:
                return next(iter(partial.values())), False
            if len(partial) > 1:
                return None, True
        return None, False

    def exactly(self, name: str) -> Locator | None:
        """The control whose accessible name *is* this literal.

        Exact rather than substring, which is the difference between an
        assertion and a wrong one. "'Invalid password' is not shown" claims an
        error message is absent; a substring match would find the control named
        "Password" inside the literal and claim the password *box* is hidden -
        a different claim about a different element.
        """
        wanted = match_key(name)
        for group in (self.scoped, self.wider):
            for locator in group:
                if locator.key == wanted:
                    return locator
        return None


def _dedup(locators: Iterable[Locator]) -> tuple[Locator, ...]:
    """One entry per (role, name), evidence unioned, in first-seen order."""
    merged: dict[tuple[str, str], Locator] = {}
    for locator in locators:
        identity = (locator.role.lower(), locator.key or locator.css)
        known = merged.get(identity)
        if known is None:
            merged[identity] = locator
            continue
        extra = tuple(ref for ref in locator.refs if ref not in known.refs)
        if extra:
            merged[identity] = Locator(
                role=known.role,
                name=known.name,
                css=known.css,
                refs=(*known.refs, *extra),
                modality=weakest(known.modality, locator.modality),
            )
        elif locator.modality != known.modality:
            # Same control, same evidence, differing warrants - keep the weaker.
            merged[identity] = Locator(
                role=known.role,
                name=known.name,
                css=known.css,
                refs=known.refs,
                modality=weakest(known.modality, locator.modality),
            )
    return tuple(merged.values())


def _why_unlocatable(element: Any, evidence: EvidenceIndex) -> str:
    """Why one declared flow element forms no target, or `""` if it does.

    The same two tests `_screen_controls` applies when it decides to skip an
    element, asked for the reason rather than for the verdict. Kept beside it
    so the explanation cannot describe a rule the skip does not follow.
    """
    recorded = evidence.controls.get(match_key(element.label))
    element_type = element.element_type.strip().lower()
    role = recorded.role if recorded is not None else ELEMENT_ROLES.get(element_type, "")
    if not role.strip():
        return (
            f"the approved flow does declare it, as a {element.element_type!r}, but "
            "that is not a kind of control with a locator role, so no target can be "
            "formed from it without inventing a selector. Either the flow should "
            "describe the control that is actually interacted with, or the case is "
            "a manual check"
        )
    if not is_locatable(role, element.label):
        return (
            f"the approved flow declares it as a {element.element_type!r} labelled "
            f"{element.label!r}, which is too generic to identify one control"
        )
    return ""


def _screen_scoped_controls(screen: Screen, evidence: EvidenceIndex) -> list[Locator]:
    """Every control recorded **on this screen**, from its own cited segments.

    Two routes to the same screen, both of them local: the segments the flow
    screen cites directly, and the observed screen keys those segments name -
    because a screen's elements may cite the action observations rather than
    the screen observation that enumerated the controls.

    Never `EvidenceIndex.controls`, which is keyed by name across the whole
    capture. That index answers "was a control of this name ever seen", and
    using it to describe one screen is what let another screen's control be
    appended here.
    """
    found: list[Locator] = []
    seen: set[tuple[str, str]] = set()
    keys: list[str] = []

    for ref in screen.iter_source_refs():
        for locator in evidence.controls_by_segment.get(ref.segment_id, ()):
            if (locator.role, locator.name) not in seen:
                seen.add((locator.role, locator.name))
                found.append(locator)
        segment = evidence.by_id.get(ref.segment_id)
        if segment is not None:
            key = segment_metadata(segment).get("screen_key")
            if isinstance(key, str) and key and key not in keys:
                keys.append(key)

    for key in keys:
        for locator in evidence.controls_by_screen_key.get(key, ()):
            if (locator.role, locator.name) not in seen:
                seen.add((locator.role, locator.name))
                found.append(locator)
    return found


def _recorded_here(name: str, scoped: Sequence[Locator]) -> Locator | None:
    """The control of this name that *this screen* recorded, if it did.

    Matched on the same folded key a target is matched on, so a flow element
    and the control it describes agree about what counts as the same name.
    `None` when the screen recorded no control of that name - which is the
    honest answer, and the point: the capture-wide index would have answered
    with another screen's control.
    """
    wanted = match_key(name)
    if not wanted:
        return None
    for locator in scoped:
        if locator.key == wanted:
            return locator
    return None


def _screen_controls(screen: Screen, evidence: EvidenceIndex) -> list[Locator]:
    """Every control one flow screen describes, from the flow and its evidence.

    The approved flow is evidence in its own right: a reviewer signed off each
    element's label and type, and each element cites the segments behind it. An
    element's role comes from a control **this screen** recorded under that
    name, and from `ELEMENT_ROLES` otherwise.
    """
    locators: list[Locator] = _screen_scoped_controls(screen, evidence)
    # What the screen's own evidence already supplies, so a flow element
    # describing one of them adds nothing. Before this, an element whose name
    # the screen had already recorded was appended a second time - and when the
    # role came from elsewhere, the two differed and the name became ambiguous.
    already = {locator.key for locator in locators}

    for element in screen.elements:
        recorded = _recorded_here(element.label, locators)
        role = (
            recorded.role
            if recorded is not None
            else ELEMENT_ROLES.get(element.element_type.strip().lower(), "")
        )
        if not is_locatable(role, element.label):
            continue
        if match_key(element.label) in already:
            # The screen recorded this control itself; the flow's description
            # of it is the same control, and a second entry would only make the
            # name resolve to two things.
            continue
        locators.append(
            Locator(
                role=role,
                name=element.label,
                refs=tuple(ref.segment_id for ref in element.source_refs),
                # **Where the role came from decides the warrant.** A recorded
                # control carries the capture's own: a browser answered to that
                # role and name. Otherwise the role was chosen from the
                # element's declared *type* - derived, never read - and this is
                # the exact construction that made a PDF-sourced locator
                # indistinguishable from a DOM-observed one.
                modality=(recorded.modality if recorded is not None else EvidenceModality.INFERRED),
            )
        )
        already.add(match_key(element.label))
    return locators
