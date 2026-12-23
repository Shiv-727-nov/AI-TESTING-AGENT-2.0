"""What a canonical test case *means*, read without reference to any runner.

This is the first of the three conversion layers, and the only one that reads
English. It answers two questions about a case:

* what does this step **do**? -> an `Operation`, which is an intent and not an
  action name. "Enter the email", "Type the email" and "Fill in the email" are
  one operation; whether some runner calls it `fill`, `type` or `setValue` is
  `capabilities.py`'s business.
* what does this case **claim** happened? -> an `OutcomeReading`, the raw
  observations a claim can be built from: a quoted literal, whether the
  sentence is about a title, about visibility, about a dialog, about where the
  user ended up, and whether it is negated.

Keeping this layer runner-free is what makes a second runner cheap: a profile
that supports a drag, a file upload or a soft assertion needs a new `Operation`
and a new mapping, not a new reader. It is also what keeps the canonical cases
authoritative — nothing here rewrites, simplifies or discards a case, it only
describes one.

**Reading is not resolving.** This module never touches evidence, so it cannot
invent a locator, a URL or a value. A reading says "this sentence names a
place"; whether that place is one the evidence knows is decided in
`convert.py` against `evidence.py`. The split is deliberate: a text heuristic
that could reach for evidence would eventually guess with it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

__all__ = [
    "AMBIGUOUS_VERBS",
    "INTERACTIVE_ROLES",
    "OPERATION_ROLES",
    "VERB_OPERATIONS",
    "WRAPPER_VERBS",
    "Claim",
    "Operation",
    "OperationReading",
    "OutcomeReading",
    "VerificationMethod",
    "effective_verb",
    "leading_verb",
    "operation_suits_role",
    "quoted_literal",
    "read_field_pairs",
    "read_operation",
    "read_operation_in_context",
    "read_outcome",
    "read_verification_method",
]


class Operation(StrEnum):
    """What a step does, in the canonical vocabulary.

    Deliberately about intent rather than mechanism, and deliberately small:
    this is the set the generator's steps actually describe. A runner that can
    do more than this is served by adding a member here *and* a mapping in
    every profile that supports it — which is the point, because an operation
    no profile can express is reported as a capability gap instead of being
    quietly turned into a click.
    """

    NAVIGATE = "navigate"
    ENTER_TEXT = "enter_text"
    CLICK = "click"
    CHOOSE_OPTION = "choose_option"
    PRESS_KEY = "press_key"
    #: A deliberate second click on the same control.
    #:
    #: **Declared precisely so that no profile supports it.** The vendored
    #: Playwright runner implements navigate, fill, click, wait, assert,
    #: select, press, hover and scroll - and no double click. Before this,
    #: "Double-click the Confirm button" was reported as `unsupported_action`,
    #: which says the *generator* used a verb nobody can read; the truth is
    #: that the verb reads perfectly and this *runner* cannot perform it. The
    #: two point at different people, and `UNSUPPORTED_CAPABILITY` is the one
    #: that points at the right one.
    #:
    #: It is emphatically not mapped to `CLICK`. A double click is the gesture
    #: an idempotency case is testing; clicking once would run a different test
    #: and pass.
    DOUBLE_CLICK = "double_click"
    HOVER = "hover"
    SCROLL = "scroll"
    WAIT = "wait"
    #: Read something on the page and check it. An assertion the runner
    #: performs mid-case, which is different from the case's expected result.
    INSPECT = "inspect"


class Claim(StrEnum):
    """What a case asserts about the application, in the canonical vocabulary.

    One claim per *kind of thing being claimed*, not per runner assertion name:
    `TEXT_PRESENT` is what "the page shows 'Welcome'" means, and a profile says
    whether it can check that and under what name.
    """

    TEXT_PRESENT = "text_present"
    TEXT_ABSENT = "text_absent"
    TEXT_EQUALS = "text_equals"
    TITLE_CONTAINS = "title_contains"
    TITLE_EQUALS = "title_equals"
    ELEMENT_VISIBLE = "element_visible"
    ELEMENT_HIDDEN = "element_hidden"
    ELEMENT_ATTACHED = "element_attached"
    ELEMENT_DETACHED = "element_detached"
    #: **The claim whose absence caused a silent downgrade.** A case stating
    #: "the checkbox is in a checked state" had no claim to become, so it was
    #: read as a visibility claim and emitted as `element_visible` - an
    #: assertion that holds whether or not the box is checked. A claim exists
    #: here for every state the registry can check, so a state nothing can
    #: check is reported as a capability gap instead of translated into a
    #: weaker neighbour.
    ELEMENT_CHECKED = "element_checked"
    ELEMENT_UNCHECKED = "element_unchecked"
    ELEMENT_ENABLED = "element_enabled"
    ELEMENT_DISABLED = "element_disabled"
    ELEMENT_FOCUSED = "element_focused"
    ELEMENT_COUNT = "element_count"
    INPUT_VALUE = "input_value"
    SELECTED_OPTION = "selected_option"
    LOCATION_CONTAINS = "location_contains"
    LOCATION_EXCLUDES = "location_excludes"
    LOCATION_EQUALS = "location_equals"
    NO_DIALOG = "no_dialog"


#: Leading verb -> operation. Keyed on the step's first word because a step's
#: action is an imperative and its first word says what it does - the same rule
#: `app.testgen.quality` uses to tell an inspection from a data entry.
#:
#: Extending this is how a new phrasing is supported. A verb that is not here
#: is reported with the verb quoted, never mapped onto a neighbouring one: the
#: difference between "select" and "click" is a different interaction, and
#: guessing between them produces a test that passes while checking the wrong
#: thing.
VERB_OPERATIONS: Mapping[str, Operation] = {
    "navigate": Operation.NAVIGATE,
    "go": Operation.NAVIGATE,
    "visit": Operation.NAVIGATE,
    "open": Operation.NAVIGATE,
    "load": Operation.NAVIGATE,
    "browse": Operation.NAVIGATE,
    "enter": Operation.ENTER_TEXT,
    "type": Operation.ENTER_TEXT,
    "fill": Operation.ENTER_TEXT,
    "input": Operation.ENTER_TEXT,
    "provide": Operation.ENTER_TEXT,
    "supply": Operation.ENTER_TEXT,
    "paste": Operation.ENTER_TEXT,
    "write": Operation.ENTER_TEXT,
    "click": Operation.CLICK,
    "tap": Operation.CLICK,
    "submit": Operation.CLICK,
    "follow": Operation.CLICK,
    "toggle": Operation.CLICK,
    "check": Operation.CLICK,
    "uncheck": Operation.CLICK,
    "select": Operation.CHOOSE_OPTION,
    "choose": Operation.CHOOSE_OPTION,
    "pick": Operation.CHOOSE_OPTION,
    "press": Operation.PRESS_KEY,
    "hit": Operation.PRESS_KEY,
    "hover": Operation.HOVER,
    "scroll": Operation.SCROLL,
    "wait": Operation.WAIT,
    "await": Operation.WAIT,
    # The reading and verifying verbs. An inspection is a step, not the case's
    # expected result, and it is never a click: "Read the product description"
    # asks the reader to look at something, and a click would exercise a
    # behaviour the case never described.
    "verify": Operation.INSPECT,
    "confirm": Operation.INSPECT,
    "assert": Operation.INSPECT,
    "expect": Operation.INSPECT,
    "observe": Operation.INSPECT,
    "ensure": Operation.INSPECT,
    "validate": Operation.INSPECT,
    "read": Operation.INSPECT,
    "inspect": Operation.INSPECT,
    "review": Operation.INSPECT,
    "examine": Operation.INSPECT,
    "note": Operation.INSPECT,
    # Looking for something is reading it, not touching it. Listed because a
    # live case opened with "Locate the Place Order button" and was reported as
    # an unreadable verb, when what it is is an inspection that does not say
    # what it would verify - a far more useful thing to be told.
    "locate": Operation.INSPECT,
    "find": Operation.INSPECT,
    "see": Operation.INSPECT,
    "look": Operation.INSPECT,
    "view": Operation.INSPECT,
    # Same family, same operation. Each was a verb a real generated suite used
    # and this table did not have, so the step was reported as an unreadable
    # verb - which blames the generator for a vocabulary gap here.
    "double": Operation.DOUBLE_CLICK,
    "doubleclick": Operation.DOUBLE_CLICK,
    "dblclick": Operation.DOUBLE_CLICK,
    "access": Operation.NAVIGATE,
    "reach": Operation.NAVIGATE,
    "return": Operation.NAVIGATE,
    "compare": Operation.INSPECT,
    "check_that": Operation.INSPECT,
    "watch": Operation.INSPECT,
}

#: Verbs that wrap another verb instead of naming an operation themselves.
#:
#: "Attempt to edit the timeline event" and "Perform a lookup" say nothing
#: about the gesture: the operation is whatever follows. A real suite used
#: these on seven steps and every one was reported as an unreadable verb, when
#: the verb that mattered was the next word.
#:
#: **Stripping a wrapper preserves the step exactly**, because the wrapper is
#: not an operation - it is a framing. `attempt` usually frames a negative
#: test ("attempt to X, expect refusal"), and the thing to automate is still
#: X; whether X is refused is the case's expected result, which is read
#: separately and is unaffected.
WRAPPER_VERBS: frozenset[str] = frozenset({"attempt", "try", "perform", "do", "proceed"})

#: Filler that sits between a wrapper and the verb it wraps, so "attempt *to*
#: edit" and "perform *a* lookup" both reach their real verb.
_WRAPPER_FILLER: frozenset[str] = frozenset({"to", "a", "an", "the"})

#: Verb -> the operations it could mean, for verbs that genuinely mean more
#: than one thing. Resolved per step by `read_operation_in_context` from the
#: canonical case, never by preferring one of them in general.
#:
#: Membership here is a statement about English, not about any application:
#: "check" is both a toggle and a verification, "select" is both choosing from
#: a list and clicking a thing, and "press" is both a keystroke and a button.
#: A verb whose two meanings would convert to the same operation does not
#: belong here.
#: The three readings a *state-changing* verb can have. "Change the claim
#: reason", "Increase the adult count", "Update the postal code" say what the
#: control should end up like and leave the gesture unsaid - so the gesture is
#: read from what the approved flow says the target is and whether the case
#: names a value. Three candidates rather than two because all three gestures
#: are real answers here, and which one applies is a property of the control.
_MODIFY_CANDIDATES = (Operation.CHOOSE_OPTION, Operation.ENTER_TEXT, Operation.CLICK)

AMBIGUOUS_VERBS: Mapping[str, tuple[Operation, ...]] = {
    "check": (Operation.CLICK, Operation.INSPECT),
    "uncheck": (Operation.CLICK, Operation.INSPECT),
    "select": (Operation.CHOOSE_OPTION, Operation.CLICK),
    "press": (Operation.PRESS_KEY, Operation.CLICK),
    # Deliberately absent from `VERB_OPERATIONS`: these verbs have no safe
    # single default. Read in context or reported, never guessed.
    "change": _MODIFY_CANDIDATES,
    "update": _MODIFY_CANDIDATES,
    "modify": _MODIFY_CANDIDATES,
    "set": _MODIFY_CANDIDATES,
    "adjust": _MODIFY_CANDIDATES,
    "increase": _MODIFY_CANDIDATES,
    "decrease": _MODIFY_CANDIDATES,
    "edit": _MODIFY_CANDIDATES,
    # "Look up a shipment" is a search: typing the identifier, or pressing the
    # control that performs it. Both are real readings and the control decides
    # which, so it is resolved in context rather than defaulted - a `lookup`
    # read as a bare click would silently drop the identifier the case names.
    "lookup": (Operation.ENTER_TEXT, Operation.CLICK),
    "search": (Operation.ENTER_TEXT, Operation.CLICK),
    # "Apply the resolution" / "Add an internal note": choosing a listed value,
    # typing one, or pressing the control that commits it.
    "apply": _MODIFY_CANDIDATES,
    "add": _MODIFY_CANDIDATES,
}

#: Roles a user can act on. Anything else is content: readable, not clickable.
INTERACTIVE_ROLES = frozenset(
    {
        "button",
        "link",
        "checkbox",
        "radio",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "tab",
        "option",
        "switch",
        "textbox",
        "searchbox",
        "combobox",
        "listbox",
        "slider",
        "spinbutton",
        "div",
    }
)

#: Roles that accept typed text.
_TEXT_ROLES = frozenset({"textbox", "searchbox", "combobox", "spinbutton", "div"})
#: Roles that offer a choice between values.
_CHOICE_ROLES = frozenset({"combobox", "listbox", "option", "radio", "select", "switch"})
#: Roles that carry a checked state.
_TOGGLE_ROLES = frozenset({"checkbox", "radio", "switch", "menuitemcheckbox", "menuitemradio"})

#: Operation -> the roles it can be performed on, or `None` for "any".
#:
#: The semantic compatibility rule, in one table. Filling a link, choosing an
#: option from a button or pressing a key into an image are all structurally
#: expressible and none of them is the test that was written, so each is
#: refused with the role named rather than emitted.
#:
#: `INSPECT` reads and so suits anything, including a heading or a cell that no
#: one can interact with - which is the point of keeping it separate from a
#: click.
OPERATION_ROLES: Mapping[Operation, frozenset[str] | None] = {
    Operation.NAVIGATE: None,
    Operation.ENTER_TEXT: _TEXT_ROLES,
    Operation.CLICK: INTERACTIVE_ROLES,
    # A choice accepts the text roles too: a recorder commonly captures a
    # `<select>` as a textbox, and the operation's meaning is carried by
    # the value the case names, not by the recorder's vocabulary. What
    # stays refused is choosing from a button or a link.
    Operation.CHOOSE_OPTION: _CHOICE_ROLES | _TEXT_ROLES,
    Operation.PRESS_KEY: INTERACTIVE_ROLES,
    Operation.HOVER: None,
    Operation.SCROLL: None,
    Operation.WAIT: None,
    Operation.INSPECT: None,
    # Declared for completeness even though no profile performs it: the table
    # is "which roles could carry this operation", which is a fact about the
    # gesture, not about any runner. `app.testgen.phase2.capabilities` is where
    # "this runner cannot" is said.
    Operation.DOUBLE_CLICK: INTERACTIVE_ROLES,
}


def operation_suits_role(operation: Operation, role: str) -> bool:
    """Whether this operation can be performed on a control of this role.

    An unknown role is accepted: the recorder's vocabulary is its own and may
    grow, and refusing a role this table has not heard of would reject a valid
    case for a missing entry rather than for a mismatch. What is refused is a
    role this table knows and knows to be wrong for the operation.
    """
    allowed = OPERATION_ROLES.get(operation)
    if allowed is None:
        return True
    key = role.strip().lower()
    if not key:
        return True
    known = INTERACTIVE_ROLES | _TEXT_ROLES | _CHOICE_ROLES | _TOGGLE_ROLES
    if key not in known:
        return True
    return key in allowed


#: A literal the case quoted. The only text an assertion may carry: a runner
#: compares it against page content, so a paraphrase would assert prose the
#: application never renders. Curly quotes included because a generated case
#: often uses them.
_QUOTED = re.compile(r"[\"'‘“]([^\"'’”]{2,200})[\"'’”]")

#: Wording that turns a claim into its negative form.
_NEGATED = re.compile(
    r"\b(not|no longer|never|without|hidden|disabled|absent|disappears?|"
    r"does ?n[o']?t|is n[o']?t|are n[o']?t)\b",
    re.IGNORECASE,
)

#: A claim about the document title rather than its body.
_TITLE = re.compile(r"\b(page )?title\b", re.IGNORECASE)

#: A claim about whether an element is on screen.
_VISIBILITY = re.compile(
    r"\b(visible|displayed|shown|appears?|hidden|invisible|disappears?)\b",
    re.IGNORECASE,
)

#: States an element can be in that are **not** "on screen", strongest match
#: first. Each names a distinct assertion in `app.contracts.assertions`, so a
#: sentence matching one must not be read as a visibility claim.
#:
#: Order matters and negatives come first: "is not checked" contains "checked",
#: and reading the positive would invert the case's meaning. Each pattern
#: therefore carries its own negation rather than leaning on `_NEGATED`, which
#: is a blunter rule written for prose.
_ELEMENT_STATES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:is |are |be |remains? )?(?:not|un)[ -]?check(?:ed|able)?\b"
            r"|\bclear(?:ed)?\b(?=[^.]*\bcheck ?box\b)",
            re.IGNORECASE,
        ),
        "unchecked",
    ),
    (
        re.compile(
            r"\b(?:check(?:ed|box is (?:now )?(?:selected|ticked))|ticked|"
            r"selected state|checked state)\b",
            re.IGNORECASE,
        ),
        "checked",
    ),
    (
        re.compile(
            r"\b(?:is |are |be |becomes? |remains? )?disabled\b|\bgreyed[ -]out\b", re.IGNORECASE
        ),
        "disabled",
    ),
    (
        re.compile(
            r"\b(?:is |are |be |becomes? |remains? )?enabled\b|\bclickable\b", re.IGNORECASE
        ),
        "enabled",
    ),
    (
        re.compile(
            r"\b(?:has|receives?|gains?|holds?) (?:keyboard )?focus\b|\bis focus(?:ed|sed)\b",
            re.IGNORECASE,
        ),
        "focused",
    ),
)


#: A claim that **no** dialog appeared. Its own pattern rather than the dialog
#: nouns plus `_NEGATED`: a bare "no" is too blunt for the general negation
#: rule, which would turn a claim about the text "No results" into its
#: opposite. Here the negator has to govern the noun.
_NO_DIALOG = re.compile(
    r"\b(no|not|without|never)\s+(?:\w+\s+){0,2}"
    r"(dialog|alert|confirm(?:ation)?(?: box)?|popup|pop-up)\b",
    re.IGNORECASE,
)

#: A claim that denies a navigation: the place it names is the one the user
#: must **not** reach. The only reading that excludes a location - "remains on
#: /cart" names a place the user *is*.
_DENIES_NAVIGATION = re.compile(
    r"\b(?:not|never|does ?n[o']?t|is n[o']?t|are n[o']?t|without)\s+"
    r"(?:\w+\s+){0,3}?"
    r"(redirect\w*|navigat\w*|route[ds]?|taken to|sent to|leave|leaving|go to)\b",
    re.IGNORECASE,
)

#: A claim about where the user is, by moving or by staying. Both mean the
#: location contains what it names.
_LOCATION = re.compile(
    r"\b(redirect\w*|navigat\w*|route[ds]?|land[s|ed]?|taken to|sent to|"
    r"arrives? (?:at|on)|stay[s|ed]?|remain[s|ed]?|kept on|returns? to|"
    r"back (?:to|on)|is (?:still )?on|displays? the)\b",
    re.IGNORECASE,
)


class VerificationMethod(StrEnum):
    """What kind of check a canonical assertion *declares* it is.

    `QAAssertion.verification_method` has always carried this, and until now
    nothing read it: the conversion inferred the kind of claim from the
    sentence alone and the declared field appeared only in the text of an
    error message. That cost real cases. "The URL reflects the Shorts path
    /shorts/eGs6beEw1BE" declares `URL` and contains a path, and the prose
    reader rejected it because the sentence says "reflects" rather than
    "navigates to" - one of 78 assertions in a single stored suite reported as
    inexpressible while the suite itself said which assertion to use.

    A declaration is a *weaker* signal than evidence, never a stronger one: it
    says which claim the author meant, and the value still has to be grounded
    in what was recorded. So this widens which sentences are read as location,
    text or state claims; it never makes a claim the evidence cannot support.

    The strings are what generators actually write, matched case- and
    punctuation-insensitively. An unrecognised one is `UNSPECIFIED`, which
    reproduces the previous behaviour exactly.
    """

    LOCATION = "location"
    TEXT = "text"
    TITLE = "title"
    ELEMENT_STATE = "element_state"
    #: The author marked this a human check. No automated claim is derived.
    MANUAL = "manual"
    UNSPECIFIED = ""


#: Declared spellings -> the method they name. Keyed on a normalised form:
#: lower-cased, with runs of non-letters collapsed to one space.
_DECLARED_METHODS: Mapping[str, VerificationMethod] = {
    "url": VerificationMethod.LOCATION,
    "url check": VerificationMethod.LOCATION,
    "location": VerificationMethod.LOCATION,
    "navigation": VerificationMethod.LOCATION,
    "page url": VerificationMethod.LOCATION,
    "ui text": VerificationMethod.TEXT,
    "text": VerificationMethod.TEXT,
    "text content": VerificationMethod.TEXT,
    "content": VerificationMethod.TEXT,
    "message": VerificationMethod.TEXT,
    "title": VerificationMethod.TITLE,
    "page title": VerificationMethod.TITLE,
    "element state": VerificationMethod.ELEMENT_STATE,
    "element": VerificationMethod.ELEMENT_STATE,
    "visibility": VerificationMethod.ELEMENT_STATE,
    "ui state": VerificationMethod.ELEMENT_STATE,
    "state": VerificationMethod.ELEMENT_STATE,
    "manual": VerificationMethod.MANUAL,
    "visual": VerificationMethod.MANUAL,
    "human": VerificationMethod.MANUAL,
}


def read_verification_method(declared: str | None) -> VerificationMethod:
    """The method a canonical assertion declares, or `UNSPECIFIED`."""
    if not declared:
        return VerificationMethod.UNSPECIFIED
    normalised = re.sub(r"[^a-z]+", " ", declared.lower()).strip()
    return _DECLARED_METHODS.get(normalised, VerificationMethod.UNSPECIFIED)


#: One `Label: value` pair inside a step's test data.
_FIELD_PAIR = re.compile(r"^\s*(?P<label>[^:,]{1,48}?)\s*:\s*(?P<value>.+?)\s*$")

#: A URL written literally. Here only to keep `read_field_pairs` from
#: dissecting one; resolving URLs is `evidence.py`'s job.
_URL_SHAPE = re.compile(r"https?://\S+")


def leading_verb(action: str) -> str:
    """The step's imperative verb, lowercased, or "" when there is none."""
    match = re.match(r"[a-z]+", action.strip().lower())
    return match.group() if match else ""


def effective_verb(action: str) -> str:
    """The verb that names the operation, with any wrapper stripped.

    "Attempt to edit the event" -> `edit`; "Perform a lookup" -> `lookup`;
    "Click Save" -> `click`. Returns the leading verb unchanged when it is not
    a wrapper, so every existing reading is untouched.

    Only one wrapper is stripped, and only when something follows it: a step
    reading "Attempt" alone names no operation and must stay unread rather
    than resolve to whatever the next sentence starts with.
    """
    words = re.findall(r"[a-z_]+", action.strip().lower())
    if not words or words[0] not in WRAPPER_VERBS:
        return leading_verb(action)
    for word in words[1:]:
        if word in _WRAPPER_FILLER:
            continue
        return word
    return words[0]


def read_operation(action: str) -> tuple[Operation | None, str]:
    """`(operation, verb)` for a canonical step, or `(None, verb)` if unread.

    `None` is an answer, not a failure: the caller reports the verb it could
    not read rather than choosing a neighbouring operation.

    The verb returned is the *effective* one, so a reported problem names the
    word that actually could not be read rather than the wrapper in front of
    it - "edit" rather than "attempt".
    """
    verb = effective_verb(action)
    return VERB_OPERATIONS.get(verb), verb


#: Wording that makes a step a verification rather than an interaction: it
#: describes a state to observe instead of a thing to do.
_OBSERVATION = re.compile(
    r"\b(present|presence|visible|displayed|shown|appears?|exists?|listed|"
    r"available|correct|contains?|includes?|reads?|says?|labell?ed|"
    r"are shown|is shown)\b",
    re.IGNORECASE,
)

#: A key a `press` could name. Deliberately the named keys and single
#: characters only: "press the Submit button" names no key.
_KEY_NAME = re.compile(
    r"^(enter|return|tab|escape|esc|space|backspace|delete|arrow(up|down|left|right)|"
    r"page(up|down)|home|end|f\d{1,2}|[a-z0-9])$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OperationReading:
    """What a step does, and - when that is unclear - why.

    `operation` is `None` for both of the honest failures, which the caller
    tells apart by `candidates`: empty means the verb was not read at all, and
    non-empty means the verb names more than one operation and the case does
    not say which. The two need different things from a human, so they are
    reported as different problems.
    """

    operation: Operation | None
    verb: str
    candidates: tuple[Operation, ...] = ()
    reason: str = ""


def read_operation_in_context(
    action: str,
    *,
    target_role: str | None = None,
    test_data: str | None = None,
    outcomes: Sequence[str] = (),
) -> OperationReading:
    """Read a step's operation, using the canonical case to settle ambiguity.

    The unambiguous verbs answer from `VERB_OPERATIONS` as they always have.
    For a verb in `AMBIGUOUS_VERBS` the case itself decides, from three things
    it states and none of them from the application under test:

    * **the value.** A step that supplies `test_data` is doing something with
      it - a toggle takes no value, so "check" with a value is a choice or an
      entry, and "press" with a key name is a keystroke.
    * **the role of the control it targets**, where the target resolved. A
      checkbox can be checked; a link cannot, and "check the links" against a
      link is an inspection.
    * **what the case claims happened.** An expected result about something
      being present, visible or correct describes an observation; the step that
      precedes it is reading, not pressing.

    When none of the three settles it the reading carries the candidates and no
    operation, and the caller reports it. That is the one outcome the old
    single-valued table could not express, and the reason a presence check was
    exported as a click.
    """
    # The *effective* verb, so a wrapped ambiguous verb is resolved in context
    # like a bare one: "Attempt to edit the window" is the same reading problem
    # as "Edit the window", and reading the wrapper instead loses it.
    verb = effective_verb(action)
    candidates = AMBIGUOUS_VERBS.get(verb)
    if candidates is None:
        return OperationReading(operation=VERB_OPERATIONS.get(verb), verb=verb)

    value = (test_data or "").strip()
    role = (target_role or "").strip().lower()
    observational = bool(_OBSERVATION.search(action)) or any(
        _OBSERVATION.search(outcome) for outcome in outcomes
    )

    if set(candidates) == {Operation.CLICK, Operation.INSPECT}:
        # A toggle is a click; a state described is an inspection.
        if role in _TOGGLE_ROLES:
            return OperationReading(Operation.CLICK, verb, candidates, "the target toggles")
        if observational:
            return OperationReading(
                Operation.INSPECT, verb, candidates, "the step describes a state to observe"
            )
        if value:
            return OperationReading(
                Operation.CLICK, verb, candidates, "the step supplies a value to apply"
            )
        return OperationReading(
            Operation.INSPECT,
            verb,
            candidates,
            "nothing marks this as a toggle, so the verification reading stands",
        )

    if set(candidates) == {Operation.CHOOSE_OPTION, Operation.CLICK}:
        # The value decides before the role does. A step that names what to
        # choose is choosing, and a capture's role fidelity is imperfect - a
        # dropdown is often recorded as a textbox, and refusing the case over
        # the recorder's vocabulary would lose a test that is perfectly clear.
        if value:
            return OperationReading(
                Operation.CHOOSE_OPTION, verb, candidates, "the step names the value to choose"
            )
        # A radio, a checkbox or a switch *is* one option rather than a list of
        # them: it is activated, and there is no value to supply. Without this
        # the shared roles - `radio` and `switch` are in both sets - read as a
        # choice, and "Select the 'Room' radio option" was reported as missing
        # the value it never needed. The `{CLICK, INSPECT}` branch above has
        # always drawn this distinction; this one did not.
        if role in _TOGGLE_ROLES:
            return OperationReading(
                Operation.CLICK,
                verb,
                candidates,
                "the target is one option that toggles rather than a list to choose from",
            )
        if role in _CHOICE_ROLES:
            return OperationReading(
                Operation.CHOOSE_OPTION, verb, candidates, "the target offers a choice"
            )
        if role and role in INTERACTIVE_ROLES - _TEXT_ROLES - _CHOICE_ROLES:
            return OperationReading(
                Operation.CLICK, verb, candidates, "the target is activated rather than chosen from"
            )
        return OperationReading(
            Operation.CHOOSE_OPTION,
            verb,
            candidates,
            "nothing marks this as an activation, so the choice reading stands and "
            "its missing value is reported",
        )

    if set(candidates) == set(_MODIFY_CANDIDATES):
        # A verb about the control's resulting state. Every branch below reads
        # a fact the canonical case or the approved flow already states - the
        # value the case names, and the role the flow declares for the target -
        # and none of them reads the sentence for intent.
        if value:
            if role in _CHOICE_ROLES - _TOGGLE_ROLES:
                return OperationReading(
                    Operation.CHOOSE_OPTION,
                    verb,
                    candidates,
                    "the step names the value and the target offers a choice between values",
                )
            if role in _TEXT_ROLES:
                return OperationReading(
                    Operation.ENTER_TEXT,
                    verb,
                    candidates,
                    "the step names the value and the target accepts typed text",
                )
            return OperationReading(
                None,
                verb,
                candidates,
                f"{verb!r} names the new state {value!r}, and nothing says whether the "
                "target takes it as typed text or as a choice - declaring the target "
                "would settle it",
            )
        if role and role in INTERACTIVE_ROLES - _TEXT_ROLES - (_CHOICE_ROLES - _TOGGLE_ROLES):
            # A stepper's "+" button, a toggle, a link: the control changes the
            # state by being activated, so one activation is the whole step.
            return OperationReading(
                Operation.CLICK,
                verb,
                candidates,
                "the target changes the state by being activated rather than by "
                "being given a value",
            )
        return OperationReading(
            None,
            verb,
            candidates,
            f"{verb!r} says the state should change and the case names neither a "
            "value to apply nor a control that changes it by being activated",
        )

    if set(candidates) == {Operation.PRESS_KEY, Operation.CLICK}:
        if value and _KEY_NAME.match(value):
            return OperationReading(Operation.PRESS_KEY, verb, candidates, "the value names a key")
        if role and role in INTERACTIVE_ROLES - _TEXT_ROLES:
            return OperationReading(
                Operation.CLICK, verb, candidates, "the target is a control to activate"
            )
        if value:
            # Both readings could emit something and the value fits neither: a
            # keystroke cannot take it and a click would discard it.
            return OperationReading(
                None,
                verb,
                candidates,
                f"{verb!r} is both a keystroke and a click, and {value!r} is not a key name",
            )
        return OperationReading(
            Operation.PRESS_KEY,
            verb,
            candidates,
            "nothing names a control to activate, so the keystroke reading stands "
            "and its missing key is reported",
        )

    # An ambiguity whose resolution is not written yet: say so rather than
    # falling through to one of the candidates.
    return OperationReading(
        None, verb, candidates, f"{verb!r} names more than one operation and no rule settles it"
    )


def quoted_literal(text: str) -> str | None:
    """The first literal the text quotes, stripped but otherwise verbatim."""
    match = _QUOTED.search(text)
    if match is None:
        return None
    return match.group(1).strip() or None


@dataclass(frozen=True)
class OutcomeReading:
    """What an expected result says, before any evidence is consulted.

    Observations rather than conclusions, so the resolver can combine them
    with what the evidence supports: a sentence that quotes a literal *and*
    names a place yields both a text claim and a location claim, and a
    sentence that names a place the evidence never recorded yields neither.
    """

    text: str
    quoted: str | None
    negated: bool
    about_title: bool
    about_visibility: bool
    denies_dialog: bool
    claims_location: bool
    denies_navigation: bool
    #: What the canonical assertion *said* it checks, where it said anything.
    #: Read alongside the sentence rather than instead of it - see
    #: `VerificationMethod`.
    declared: VerificationMethod = VerificationMethod.UNSPECIFIED
    #: The named state this sentence is about - `checked`, `enabled` and the
    #: rest - or `None` when it names none and the reading is about whether
    #: the element is on screen at all.
    element_state: str | None = None

    @property
    def about_location(self) -> bool:
        """Whether this reading is about where the user ended up.

        True when the sentence says so **or** the assertion declared `URL`.
        The declaration is what rescues a sentence phrased in words the
        location pattern does not list.
        """
        return self.claims_location or self.declared is VerificationMethod.LOCATION

    @property
    def about_text(self) -> bool:
        """Whether this reading is about text the application renders."""
        return self.declared is VerificationMethod.TEXT

    @property
    def about_state(self) -> bool:
        """Whether this reading is about an element's state at all.

        Either because the sentence says so - on screen, or in one of the
        named states - or because the assertion declared `element state`.
        """
        return (
            self.about_visibility
            or self.element_state is not None
            or self.declared is VerificationMethod.ELEMENT_STATE
        )

    @property
    def claims_title(self) -> bool:
        return self.about_title or self.declared is VerificationMethod.TITLE

    @property
    def human_only(self) -> bool:
        """The author marked this a human check, so no claim is derived.

        Honoured rather than second-guessed: a case that says a person has to
        look at something is a legitimate test, and inventing an automated
        assertion for it would report a check nobody asked for as performed.
        """
        return self.declared is VerificationMethod.MANUAL

    def text_claim(self) -> Claim:
        """Which text claim a quoted literal makes here."""
        if self.claims_title:
            return Claim.TITLE_CONTAINS
        return Claim.TEXT_ABSENT if self.negated else Claim.TEXT_PRESENT

    def visibility_claim(self) -> Claim:
        """Which claim about an element's state this sentence makes.

        **Not only visibility, despite the name.** A sentence naming a state
        the platform can check - checked, enabled, disabled, focused - makes
        *that* claim; only a sentence naming no such state falls back to
        visibility. Before this, every state question was answered
        `ELEMENT_VISIBLE`, which is an assertion that holds whether or not the
        state the case is about ever occurred.

        The name is kept because every call site means "the claim this
        element-state reading makes", and that is what it has always returned.
        """
        if self.element_state is not None:
            return _STATE_CLAIMS[self.element_state]
        return Claim.ELEMENT_HIDDEN if self.negated else Claim.ELEMENT_VISIBLE

    def location_claim(self) -> Claim:
        return Claim.LOCATION_EXCLUDES if self.denies_navigation else Claim.LOCATION_CONTAINS


def read_outcome(text: str, *, declared: str | None = None) -> OutcomeReading:
    """Read an expected result. Pure: no evidence, no runner, no invention.

    `declared` is the canonical assertion's own `verification_method`, where
    the outcome came from one. Omitting it reads the sentence alone, which is
    what a prose `expected_result` has and what every caller did before this
    argument existed.
    """
    return OutcomeReading(
        text=text,
        quoted=quoted_literal(text),
        negated=bool(_NEGATED.search(text)),
        about_title=bool(_TITLE.search(text)),
        about_visibility=bool(_VISIBILITY.search(text)),
        denies_dialog=bool(_NO_DIALOG.search(text)),
        claims_location=bool(_LOCATION.search(text)),
        denies_navigation=bool(_DENIES_NAVIGATION.search(text)),
        declared=read_verification_method(declared),
        element_state=_element_state(text),
    )


#: Named state -> the claim it makes. Beside the patterns, so a state cannot be
#: recognised and then have no claim to become.
_STATE_CLAIMS: Mapping[str, Claim] = {
    "checked": Claim.ELEMENT_CHECKED,
    "unchecked": Claim.ELEMENT_UNCHECKED,
    "enabled": Claim.ELEMENT_ENABLED,
    "disabled": Claim.ELEMENT_DISABLED,
    "focused": Claim.ELEMENT_FOCUSED,
}


def _element_state(text: str) -> str | None:
    """The named state this sentence is about, or `None`.

    First match wins and the order is negatives-first, because "is not checked"
    contains "checked" and the positive reading would invert the claim.
    """
    for pattern, state in _ELEMENT_STATES:
        if pattern.search(text):
            return state
    return None


def read_field_pairs(test_data: str) -> Sequence[tuple[str, str]] | None:
    """`Label: value` pairs, when the whole value is a list of them.

    "Country: USA, City: NY" is two fields; "invalid-email" is one value and
    "https://host/path" is not a label at all. Two or more pairs are required
    and every comma-separated part has to parse, so a value that merely
    contains a colon is never split - the test data of a case is data, and
    dissecting it on a guess would change what the test enters.
    """
    parts = [part for part in test_data.split(",") if part.strip()]
    if len(parts) < 2:
        return None
    pairs: list[tuple[str, str]] = []
    for part in parts:
        match = _FIELD_PAIR.match(part)
        if match is None or _URL_SHAPE.search(part):
            return None
        label, value = match.group("label").strip(), match.group("value").strip()
        if not label or not value:
            return None
        pairs.append((label, value))
    return pairs
