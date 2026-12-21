"""Deterministic quality gates for a **generated** test suite (M5.2).

M5 made a generated suite structurally valid and fully traceable. It did not
make it *executable*. A real run produced 55 QA cases and 6 developer cases
that passed every gate and still contained:

* a step titled "Enter email with spaces and uppercase" whose `test_data` was
  `Test@Example.com` — no spaces anywhere, so the case cannot exercise the
  normalization rule it claims to test;
* "Use a locked account" as the whole precondition of a lockout case, with
  nothing saying how a tester or a fixture is supposed to produce one;
* `expected_result` of "Information is shown as per marketplace support",
  which asserts nothing a tester could pass or fail;
* a developer assertion comparing against `expectedDecimal`, an identifier the
  case never defines.

Each of those is decidable **from the artifact alone**, which is what makes it
a job for code rather than for the prompt. This module holds only checks of
that kind. Everything semantic — whether 999.99 is the right boundary, whether
a cart-merge case asserts the quantity the source implies — stays in the
prompt and in human review, because a validator that guesses at meaning
rejects correct work.

**Deliberately conservative.** Every check is written to be silent unless the
artifact contradicts itself:

* a claim about the *input* is only checked when the model actually supplied a
  value, so a null `test_data` is never a quality failure by itself;
* a value may be supplied inline in the action, in `test_data`, or defined in
  the case's `preconditions` — any of the three satisfies the requirement;
* the vague-result and non-actionable-assertion checks match the **whole**
  normalized string against a curated set of patterns, never a keyword found
  somewhere inside an otherwise precise sentence;
* state-dependent setup is demanded only when a recognized state qualifier
  lands on a recognized stateful entity, and any one of many mechanism words
  satisfies it.

**Rules are composed, never enumerated per scenario.** The state-dependency
check began as a list of twelve business scenarios — "locked account",
"expired coupon", "payment gateway failure" — and that shape does not survive
contact with a second application: every new domain needed a new entry, so a
SaaS suite's "suspended subscription" and a VCS suite's "archived repository"
went unchecked until someone thought to add them. It is now the product of two
domain-neutral vocabularies, `_STATE_QUALIFIER` and `_STATEFUL_ENTITY`, so
extending coverage is adding a word rather than adding a branch. Nothing in
this module names an application, a project, a screen or a test ID; a
`test_id` appears in a `QualityProblem` only as the diagnostic address of the
case that carries it, and never as an input to a rule.

**Nothing here reads `SourceSegment.source_type`, and nothing here can.** The
input is a `TestSuite`, which is what every adapter's segments converge on
after generation, so a transcript, a PDF, an audio transcription and a
Playwright walkthrough capture are held to one contract by construction rather
than by agreement. There is no per-format branch to keep in step.

**Languages it can read, and languages it declines to judge.** The prose rules
are Latin-script vocabularies covering English and transliterated
Hindi/Hinglish, which is what this pipeline's transcripts actually contain. An
action written in Tamil, Devanagari or any other non-Latin script matches none
of them, and the honest answer there is *no opinion*: `_is_readable` gates the
checks that depend on understanding the prose, so such a case is left to human
review rather than passed off as validated or rejected on a guess. The
structural checks still apply, because they compare the artifact against
itself rather than against a vocabulary.

**Generation and approval.** `app.schemas.TestSuite` stays permissive, because
a human reviewer may legitimately save a suite mid-edit. This module is called
from `app.testgen.service._validate`, which refuses to persist a generated
suite that fails it, and from
`app.testgen.approval_service.TestSuiteApprovalService`, which refuses to
endorse one — including a suite generated before this gate existed. Editing is
deliberately not gated: a reviewer has to be able to create a version in order
to fix one.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum

from app.schemas.enums import ExecutionStatus
from app.schemas.flow import Flow
from app.schemas.testing import QATestCase, QATestStep, TestSuite, UnitTestCase
from app.testgen.analysis import behaviour_coverage, duplicate_report
from app.testgen.semantics import (
    claims_a_source_path,
    claims_inspection,
    invented_literal_expectations,
    missing_assertions,
    thin_fields,
    unsupported_explicit_claim,
)
from app.testgen.step_inputs import step_input_is_defined

__all__ = [
    "QualityProblem",
    "Severity",
    "behaviour_coverage_warnings",
    "check_quality",
    "lost_exact_text",
    "problem_lines",
    "review_warnings",
]


class Severity(StrEnum):
    """Whether a finding blocks, or is for a human to weigh.

    The split exists because these checks differ in kind. "This assertion
    compares against a symbol nothing defines" is a contradiction inside the
    artifact and no judgement is involved. "This expected result asserts a
    count the setup never establishes" is a strong hint and occasionally a
    false alarm, because the number may be derivable. Blocking on the second
    would make the gate something people route around; staying silent about it
    would waste a real signal.
    """

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class QualityProblem:
    """One decidable quality defect, addressed to the case that carries it.

    `path` locates it the way the traceability report does, so a repair prompt
    and a stored diagnostic speak one language. `kind` is a stable slug a
    caller may group or count by without parsing prose.
    """

    path: str
    test_id: str
    kind: str
    detail: str
    #: `ERROR` means the artifact contradicts itself or cannot be executed as
    #: written — provable from the artifact, so it blocks. `WARNING` means a
    #: deterministic check found something a human should look at but cannot
    #: prove is wrong; it never blocks. Keeping the two apart is what lets the
    #: advisory checks be useful without a validator pretending to certainty it
    #: does not have.
    severity: Severity = Severity.ERROR

    def line(self) -> str:
        """The prompt-ready line, carrying the case ID a reader needs."""
        return f"{self.path} ({self.test_id}): {self.detail}"

    def to_dict(self) -> dict[str, str]:
        return {
            "path": self.path,
            "test_id": self.test_id,
            "kind": self.kind,
            "detail": self.detail,
            "severity": self.severity.value,
        }


# --- helpers ---------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Lowercased, whitespace-collapsed, and stripped of trailing punctuation.

    Only for the whole-string pattern checks. Never used to decide anything
    about a `test_data` value, whose exact characters are the subject.
    """
    return re.sub(r"\s+", " ", text).strip().rstrip(".!").strip().lower()


def _has_outer_whitespace(value: str) -> bool:
    return value != value.strip()


def _has_any_whitespace(value: str) -> bool:
    return bool(re.search(r"\s", value))


def _has_uppercase(value: str) -> bool:
    return any(char.isupper() for char in value)


def _has_lowercase(value: str) -> bool:
    return any(char.islower() for char in value)


#: Claims an action can make about the *characters of its own input*, each with
#: the predicate that decides whether the supplied value actually carries the
#: property. Checked only when a value was supplied: these catch a value that
#: contradicts its own action, not a missing one.
#:
#: The whitespace pair is split deliberately. "Surrounding"/"leading"/
#: "trailing"/"padded" name the outside of the string, so only outer
#: whitespace satisfies them. A bare "with spaces" might legitimately mean
#: spaces *inside* the value ("my pass word"), so any whitespace satisfies it —
#: which still catches the live failure, where the value had no whitespace at
#: all.
_INPUT_CLAIMS: tuple[tuple[re.Pattern[str], Callable[[str], bool], str], ...] = (
    (
        re.compile(r"\b(surrounding|leading|trailing|padded|padding)\b", re.IGNORECASE),
        _has_outer_whitespace,
        (
            "the action says the input is padded, but the value has no leading "
            "or trailing whitespace. Supply the value exactly as it is typed, "
            'e.g. "  Test@Example.com  ".'
        ),
    ),
    (
        re.compile(
            r"\b(with|containing|contains|including|includes|has)\s+"
            r"(extra\s+|multiple\s+)?(white\s?space|spaces|blanks)\b",
            re.IGNORECASE,
        ),
        _has_any_whitespace,
        (
            "the action says the input contains spaces, but the value contains "
            "no whitespace at all. Put the spaces in the value, or drop the "
            "claim from the action."
        ),
    ),
    (
        re.compile(r"\b(upper\s?case|mixed[\s-]?case|capitali[sz]ed)\b", re.IGNORECASE),
        _has_uppercase,
        (
            "the action says the input is upper or mixed case, but the value "
            "has no uppercase character."
        ),
    ),
    (
        re.compile(r"\blower\s?case\b", re.IGNORECASE),
        _has_lowercase,
        ("the action says the input is lower case, but the value has no lowercase character."),
    ),
)

#: Verbs that mean "this step consumes an input value". A step whose action
#: does not match any of them — "Submit", "Click Continue", "Open the cart" —
#: is never asked for `test_data`, which is the point: a click after earlier
#: steps supplied the inputs genuinely needs none.
_DATA_VERBS = re.compile(
    r"\b("
    r"enter|entering|type|typing|input|fill|filling|provide|providing|supply|"
    r"supplying|paste|pasting|upload|uploading|attach|attaching|set|setting|"
    r"specify|specifying|search\s+for|apply|applying|submit\s+the\s+form\s+with"
    # Transliterated Hindi/Hinglish, which this pipeline positively expects: a
    # QA session recorded in Hinglish produces actions like "email daalo" or
    # "password likho". Latin script, so the same regex reaches them, and no
    # branch on where the words came from is needed or wanted.
    r"|daal|daalo|daalein|daaliye|dalo|bharo|bharein|bhariye|likho|likhein|"
    r"likhiye|type\s+karo|enter\s+karo|bhejo|bhejein"
    r")\b",
    re.IGNORECASE,
)

#: Verbs that mean "this step *looks at* something". A step whose action opens
#: with one of them inspects, verifies or asserts; it does not enter data, so
#: `test_data` is legitimately null however the rest of the sentence reads.
#:
#: This exists because several `_DATA_VERBS` are also ordinary nouns, and an
#: inspection step is exactly where they appear as nouns: "Verify screen layout
#: contains no **input** fields" was reported as consuming an input, and so
#: were "Confirm the field **type** is password", "Check that the **upload**
#: button is disabled" and "Observe a **set** of options is shown". Every one
#: of them is a false positive, and rejecting a suite for them teaches a
#: generator to stop writing verification steps.
#:
#: **Anchored to the start, because the imperative verb governs the step.** A
#: step's action is an instruction, so its leading verb says what the step
#: does; a data verb further along is what the step looks at, not what it
#: does. "Enter the code and verify the error" still leads with `Enter` and is
#: still held to the data requirement.
#:
#: The residual case is a step that genuinely does both ("Verify the form by
#: entering a long email"), which this skips. That is not a gap this check
#: should close: one action per step is already a prompt rule, so such a step
#: is malformed for a different reason and is left to human review rather than
#: reported as missing data.
_INSPECTION_ACTION = re.compile(
    r"^\s*(?:then\s+|and\s+|also\s+)*"
    r"(?:verify|verifies|verified|verifying"
    r"|check|checks|checked|checking"
    r"|confirm|confirms|confirmed|confirming"
    r"|observe|observes|observed|observing"
    r"|inspect|inspects|inspected|inspecting"
    r"|assert|asserts|asserted|asserting"
    r"|ensure|ensures|ensured|ensuring"
    r"|validate|validates|validated|validating"
    r"|review|reviews|reviewed|reviewing"
    r"|examine|examines|examined|examining"
    r"|see|sees|read|reads|note|notes|notice|notices"
    r"|count|counts|compare|compares|measure|measures"
    r")\b",
    re.IGNORECASE,
)


#: Phrases that say, in so many words, that the step supplies **no** input:
#: "without entering data", "leave the fields blank", "submit with empty
#: fields". A negative case that deliberately submits nothing is a real test,
#: and `test_data` is correctly null for it.
#:
#: `_DATA_VERBS` alone cannot see this, because the verb it matches is the one
#: being negated: "Click Log In button without entering data" matches
#: `entering` and was reported as missing its value.
_NO_INPUT_INTENT = re.compile(
    r"""(
        # "without entering data", "without first entering the password"
        \bwithout\s+(?:\w+\s+){0,3}
            (?:enter|entering|type|typing|fill|filling|input|inputting|provid\w*
              |suppl\w*|past\w*|upload\w*|attach\w*|specify\w*|set|setting
              |data|input|values?|credentials|text|details)\b
        # "with no data", "without any input"
      | \b(?:with|using)\s+(?:no|empty|blank)\s+
            (?:data|input|inputs|values?|fields?|credentials|form|text)\b
      | \bwithout\s+any\s+(?:data|input|values?|credentials|text|details)\b
        # "no data entered", "zero values supplied"
      | \b(?:no|zero)\s+(?:data|input|values?|credentials|text|details)\s+
            (?:entered|typed|supplied|provided|filled|given|present)\b
        # "blank form", "empty fields" ... and "input fields empty"
      | \b(?:blank|empty|unfilled)\s+(?:field|fields|form|input|inputs|value|values)\b
      | \b(?:field|fields|form|input|inputs)\s+(?:blank|empty|unfilled)\b
        # "leave the password blank", "leaving Accept Terms unchecked"
      | \b(?:leave|leaves|leaving|left)\b[^.]{0,40}?
            \b(?:blank|empty|unfilled|unchecked|untouched|at\s+its\s+default)\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)


def _supplies_no_input(action: str) -> bool:
    """Whether `action` says it enters nothing at all.

    **Positional, because order is what distinguishes the two cases.** A step
    that enters something and then leaves something else alone names the entry
    first ``— "Fill all fields but leave Accept Terms unchecked", "Enter the
    email but leave the password blank" ``— so a data verb *before* the
    no-input phrase means the step really does supply a value and is still held
    to it. A step that supplies nothing has no data verb before the phrase:
    the only one it contains is the verb the phrase negates.

    Keeping this positional is what stops the rule becoming an opt-out: no
    suffix appended to "Enter the email address" can excuse its missing value.
    """
    intent = _NO_INPUT_INTENT.search(action)
    if intent is None:
        return False
    return not any(match.start() < intent.start() for match in _DATA_VERBS.finditer(action))


#: Whether a string carries any Latin letter. The English and Hinglish rules
#: above are Latin-script vocabularies, so an action written wholly in Tamil,
#: Devanagari, Bengali or any other non-Latin script matches none of them —
#: and a validator that then concluded "no data verb, therefore fine" would be
#: right by accident while a validator concluding "unrecognized, therefore
#: broken" would be wrong on purpose.
#:
#: Both failure modes are avoided by saying so explicitly: the semantic
#: checks that depend on reading the action are **skipped** for text this
#: module cannot read, and the case is left to human review rather than
#: silently passed off as validated. Structural checks that do not require
#: understanding the prose — a placeholder in an assertion, an undefined
#: expected symbol, a value contradicting a claim — still apply, because they
#: compare the artifact against itself.
_LATIN_LETTER = re.compile(r"[A-Za-z]")


def _is_readable(text: str) -> bool:
    """Whether the prose rules can honestly be applied to `text`.

    Conservative on purpose: `False` means "this module has no opinion", never
    "this is wrong". See `_LATIN_LETTER`.
    """
    return bool(_LATIN_LETTER.search(text))


#: An action may carry its own value: a quoted literal, a number, an email, or
#: a SHOUTED_TOKEN like a coupon code. Any of these means the value is in hand
#: and `test_data` would only repeat it.
_INLINE_VALUE = re.compile(
    r"""(
        "[^"]+"            # "Express shipping"
      | '[^']+'            # 'user@example.com'
      | `[^`]+`            # `locked_user`
      | \d                 # any digit: 999.99, 5 items, 15 minutes
      | \S+@\S+\.\S+       # an email
      | \b[A-Z][A-Z0-9_]{3,}\b   # SAVE10, EXPIRED_COUPON
    )""",
    re.VERBOSE,
)

#: --- state dependency, composed rather than enumerated -----------------------
#:
#: A case may depend on a system state it does not create. Someone has to
#: produce that state, so the suite has to say how.
#:
#: The first version of this check carried a list of twelve *business
#: scenarios* — "locked account", "expired coupon", "payment gateway failure".
#: That list was the wrong shape: every new domain needed a new entry, so a
#: SaaS suite's "suspended subscription" or a VCS suite's "archived
#: repository" went unchecked until someone thought to add it. The rule is
#: composed from two domain-neutral vocabularies instead:
#:
#:   <state qualifier> applied to a <stateful entity>
#:
#: Both are vocabularies of *words*, not of scenarios, so extending coverage
#: is adding a term — never adding a branch. Nothing here names an
#: application, a project or a test ID.
#:
#: Matched against the case's title, preconditions and step actions — never
#: against `expected_result`, where the same words describe an *outcome* the
#: case causes rather than a precondition it requires.

#: Entities whose state lives in the system under test rather than in the
#: keystrokes of the test. Deliberately broad across domains: commerce,
#: billing, identity, content, logistics, CI and support all appear, because
#: the rule must work on a suite this repository has never seen.
_STATEFUL_ENTITY = r"""(?:
    account|user|customer|member|buyer|seller|vendor|merchant|tenant|
    workspace|organi[sz]ation|team|profile|
    product|item|sku|article|listing|catalogue|catalog|inventory|stock|
    order|cart|basket|invoice|payment|transaction|refund|chargeback|
    coupon|promo|promotion|voucher|discount|offer|
    subscription|plan|licen[cs]e|entitlement|quota|credit|balance|wallet|card|
    session|token|credential|password|passcode|key|secret|permission|role|
    document|file|attachment|record|folder|
    shipment|delivery|consignment|parcel|address|region|country|zone|pincode|
    postcode|
    repositor(?:y|ies)|branch|commit|pipeline|build|job|queue|
    device|endpoint|gateway|webhook|integration|connection|feed|channel|
    campaign|review|rating|wishlist|reservation|booking|slot|appointment|
    polic(?:y|ies)|contract|claim|ticket|issue
)"""

#: Non-default states an entity has to be *put into*. A positive or default
#: state ("valid", "active", "new") is deliberately absent: this names the
#: states that cost setup, not every adjective.
_STATE_QUALIFIER = r"""(?:
    lock(?:ed|out)?|suspend(?:ed)?|ban(?:ned)?|block(?:ed)?|blacklisted|
    disabled|deactivated|inactive|dormant|
    archived|deleted|removed|purged|discontinued|deprecated|retired|
    expired|elapsed|stale|lapsed|overdue|delinquent|past[\s-]due|
    revoked|cancell?ed|voided|refunded|reversed|disputed|
    unverified|unconfirmed|unvalidated|unapproved|unauthenticated|
    unauthori[sz]ed|unregistered|
    quarantined|frozen|throttled|rate[\s-]limited|restricted|
    unsupported|unserviceable|unavailable|undeliverable|
    out[\s-]of[\s-]stock|oversold|backordered|exhausted|depleted|
    redeemed|consumed|used|spent|
    insufficient|zero|low|limited|
    pending|failed|failing|timed[\s-]out|timeout|outage|unreachable|degraded|
    duplicate|orphaned|corrupt(?:ed)?|
    hidden|unpublished|draft|closed|
    invalid|malformed|incorrect|wrong|mismatched|non[\s-]?existent|missing
)"""

#: Qualifiers that describe *the value the test types*, not a state the system
#: has to be put into. "Enter an invalid email" needs a string, not a fixture.
#: A match on one of these is dropped when the case supplies any value, which
#: is what keeps the rule off ordinary negative-input cases.
_VALUE_SHAPED_QUALIFIERS = frozenset(
    {
        "invalid",
        "malformed",
        "incorrect",
        "wrong",
        "mismatched",
        "nonexistent",
        "non-existent",
        "non existent",
        "missing",
    }
)

#: A state qualifier attached to a stateful entity, in either order, with up to
#: two words of slack between them. Both orders are needed and both occur in
#: real suites: "unsupported shipping region" qualifies forwards, "gateway
#: timeout" and "account lock" qualify backwards.
#: Filler allowed between a qualifier and the entity it qualifies — any word
#: that is **not** a determiner or possessive.
#:
#: That exclusion is the whole of the outcome/precondition distinction, and it
#: is grammatical rather than guessed. A qualifier sitting directly on a noun
#: is attributive and names a state the case *requires*: "locked account",
#: "unsupported shipping region". Put a determiner in between and the same word
#: is a verb describing what the case *causes*: "repeated failures lock the
#: account" asserts an outcome, and demanding a fixture for it would be a
#: false positive on a correct test.
_NOT_A_DETERMINER = r"(?!(?:the|a|an|this|that|these|those|its|their|his|her|our|your|my)\b)\w+"

_QUALIFIED_ENTITY = re.compile(
    rf"\b(?P<qualifier>{_STATE_QUALIFIER})\s+(?:{_NOT_A_DETERMINER}\s+){{0,2}}"
    rf"(?P<entity>{_STATEFUL_ENTITY})\b"
    rf"|\b(?P<entity2>{_STATEFUL_ENTITY})\s+(?:{_NOT_A_DETERMINER}\s+){{0,1}}"
    rf"(?P<qualifier2>{_STATE_QUALIFIER})\b",
    re.IGNORECASE | re.VERBOSE,
)

#: Parties a test can act *as*, or act *on behalf of*. Narrower than
#: `_STATEFUL_ENTITY` on purpose: only an actor can own data.
_PARTY = r"""(?:
    user|customer|account|member|buyer|shopper|client|person|
    seller|vendor|merchant|supplier|tenant|organi[sz]ation|team|employee|agent
)"""

#: Data belonging to a party the test is not acting as. Authorization cases
#: turn on it, and it cannot be assumed into existence: a second party and
#: their record both have to be created.
#:
#: The **possessive is required**, and that is the whole discriminator. An
#: earlier version matched "<determiner> <any entity>" and flagged "enter a
#: different confirm password" — a typed value, not a second party's record.
#: "Another user's order" owns something; "a different password" does not.
_OTHER_PARTY_DATA = re.compile(
    rf"\b(?:another|other|different|someone\s+else|a\s+second|a\s+different)\s+"
    rf"(?:\w+\s+){{0,1}}{_PARTY}'s\b"
    rf"|\bsomeone\s+else's\b",
    re.IGNORECASE | re.VERBOSE,
)

#: An entity pinned to an exact quantity — "stock at 5", "balance of 0",
#: "quota is zero". A specific count is a seeded state, not something a tester
#: can wish for.
_QUANTIFIED_ENTITY = re.compile(
    rf"\b{_STATEFUL_ENTITY}\s+(?:level\s+|quantity\s+|count\s+)?"
    rf"(?:is|at|of|set\s+to|=)\s*(?:zero|none|\d+)\b",
    re.IGNORECASE | re.VERBOSE,
)

#: Words that describe *how* a state is produced. Any one of them in the
#: preconditions, the step data or a developer case's setup satisfies the
#: reproducibility requirement — the check asks that a mechanism be named, not
#: that it be named in a particular way.
_SETUP_MECHANISMS = re.compile(
    r"\b("
    r"fixture|fixtures|factory|seed|seeds|seeded|seeding|create|creates|created|"
    r"configure|configures|configured|configuration|set\s?up|setup|insert|inserted|"
    r"simulate|simulates|simulated|simulation|stub|stubs|stubbed|mock|mocks|mocked|"
    r"force|forced|preset|provision|provisioned|arrange|script|migration|"
    r"admin|database|db|api|endpoint|sandbox|test\s+double|"
    # Ways a harness produces a state that are not "seeding" a row: replaying
    # an event, building a payload, injecting a fault. This vocabulary only
    # ever *satisfies* the rule, so extending it can relax a verdict but never
    # tighten one — which makes adding an honest synonym the safe direction.
    r"harness|construct|constructs|constructed|build|builds|built|"
    r"replay|replays|replayed|re-?post|re-?posts|re-?posted|re-?send|re-?sends|"
    r"inject|injects|injected|prepare|prepares|prepared|generate|generates|"
    r"generated|trigger|triggers|triggered|fake|fakes|faked|double"
    r")\b"
    # Snake-case fixture names are the usual way to say this in a developer
    # case, and a plain word boundary misses them: "_" is a word character, so
    # `\bfactory\b` never matches `user_factory`.
    r"|\b\w+_(factory|fixture|mock|stub|seed|double|builder)\b",
    re.IGNORECASE,
)

#: The **verbs** among the setup mechanisms, for reading a step's *action*.
#:
#: `_SETUP_MECHANISMS` is right for a precondition, where "via the admin
#: screen" or "through the test API" states how a state is reached. It is wrong
#: for an action, because the same nouns appear in steps that merely *use* the
#: thing: "call the admin API with a revoked token" exercises the API and sets
#: up nothing, and counting it would have let a revoked-token state pass with
#: no route to it at all.
#:
#: A verb in an action is the tester doing the setup, which is the distinction
#: that makes a self-establishing case readable: "create a record", "archive
#: that record", "open the archived record" is reproducible by construction -
#: the "create" is what carries it.
#:
#: **No verb that doubles as a state qualifier belongs here.** `archive` was in
#: the first draft and had to come out: "push a commit to an archived
#: repository" matched it on the *qualifier*, and a step that pushes to an
#: archived repository archives nothing. The same reasoning keeps block, lock,
#: suspend and ban out.
_SETUP_ACTIONS = re.compile(
    r"\b("
    r"creat(?:e|es|ed|ing)|seed(?:s|ed|ing)?|insert(?:s|ed|ing)?|"
    r"configur(?:e|es|ed|ing)|provision(?:s|ed|ing)?|arrang(?:e|es|ed|ing)|"
    r"prepar(?:e|es|ed|ing)|generat(?:e|es|ed|ing)|build(?:s|ing)?|built|"
    r"construct(?:s|ed|ing)?|simulat(?:e|es|ed|ing)|stub(?:s|bed|bing)?|"
    r"mock(?:s|ed|ing)?|forc(?:e|es|ed|ing)|preset|replay(?:s|ed|ing)?|"
    r"inject(?:s|ed|ing)?|trigger(?:s|ed|ing)?|"
    r"import(?:s|ed|ing)?|upload(?:s|ed|ing)?|register(?:s|ed|ing)?"
    r")\b",
    re.IGNORECASE,
)

#: `expected_result` strings that assert nothing a tester could pass or fail.
#: Anchored to the whole normalized string on purpose: a precise result that
#: happens to contain one of these words — "The order succeeds and order id
#: ORD-1 is shown" — must not match.
_VAGUE_RESULTS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(the\s+)?(system|application|app|page|site|service)\s+handles\s+(this|it|that|the\s+\w+)(\s+\w+)?$"
    ),
    re.compile(
        r"^(a|an|the)\s+(standard|normal|appropriate|suitable|valid|proper)\s+(status|response|message|error|code)(\s+code)?\s+is\s+(returned|shown|displayed|received)$"
    ),
    re.compile(
        r"^(the\s+)?(operation|action|request|process|flow)\s+(succeeds|is successful|completes|completes successfully|works)$"
    ),
    re.compile(r"^(it|this|that|everything)\s+works(\s+(as expected|correctly|fine|properly))?$"),
    re.compile(
        r"^(the\s+)?(behaviour|behavior|result|outcome|output)\s+is\s+(correct|as expected|valid|fine)$"
    ),
    re.compile(r"^(works|succeeds|passes|no errors?|no issues?|success|ok)$"),
    re.compile(r"^(the\s+)?\w+\s+(is|are)\s+(shown|displayed|handled)\s+as\s+per\s+\w+\s+support$"),
    re.compile(r"^.*\bas\s+per\s+(marketplace|vendor|platform|business)\s+support$"),
)

#: Assertions that are not assertions. Same whole-string anchoring, same
#: reason.
_NON_ACTIONABLE_ASSERTIONS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(the\s+)?(function|method|component|code|test|it)\s+works(\s+(as expected|correctly))?$"
    ),
    re.compile(r"^(works|passes|succeeds|no errors?|no exceptions?|is correct|correct|ok|true)$"),
    re.compile(
        r"^(the\s+)?(result|output|value|response)\s+is\s+(correct|valid|as expected|fine)$"
    ),
    re.compile(r"^(it|this)\s+(behaves|performs)\s+as\s+expected$"),
    re.compile(r"^assert\s+(true|ok|success)$"),
)

#: Placeholders a generated assertion must not be left holding.
#:
#: A bare `...` is deliberately **not** here. It was, and it immediately
#: rejected `assert evaluate(...) is True` — where the ellipsis is the ordinary
#: Python convention for elided arguments, not an unfinished thought. Prose
#: assertions use it the same way. Vague inputs like that are real, but they
#: are a judgement about completeness rather than a contradiction in the
#: artifact, so they belong to prompt rule 22 and to review, not here.
_PLACEHOLDERS = re.compile(
    r"(\bTODO\b|\bTBD\b|\bFIXME\b|\bXXX\b|\?\?\?"
    r"|<[^>]*(value|expected|todo|placeholder|insert)[^>]*>"
    r"|\bplaceholder\b|\bsome_?value\b)",
    re.IGNORECASE,
)

#: Prefixes whose presence in an identifier is a *claim about the identifier*:
#: that it holds a reference value the test compares against. `expectedTotal`,
#: `original_total` and `baselineCount` all promise a value the case must have
#: established somewhere; an assertion comparing against one the case never
#: defines is a broken test whatever the domain.
#:
#: Keyed on the naming convention rather than on a vocabulary of real
#: identifiers, which is what makes it general: the next project's
#: `priorBalance` is covered without this module learning the word. A new
#: convention is a new prefix, not a new branch.
_REFERENCE_VALUE_PREFIXES = (
    "expected",
    "original",
    "baseline",
    "previous",
    "prior",
    "initial",
)

#: An identifier *named* as a reference value — `expectedDecimal`,
#: `original_total`. The character after the prefix must be an underscore or a
#: capital, so the English words "expected total" in a prose assertion are not
#: mistaken for a symbol the case forgot to define.
#:
#: Deliberately **not** every undefined-looking identifier. An assertion's
#: subject is normally a local the function under test produced —
#: `calculatedTotal` in `assertEquals(expectedDecimal, calculatedTotal)` is the
#: result, not a missing fixture — so flagging every bare compound identifier
#: would reject correct tests. The naming convention is the honest signal, and
#: anything beyond it is a judgement for review.
_EXPECTED_SYMBOL = re.compile(
    r"\b(?:" + "|".join(_REFERENCE_VALUE_PREFIXES) + r")[A-Z_][A-Za-z0-9_]*\b"
)

#: A backticked identifier in a step: this suite's convention for "a named
#: fixture, seeded record or test double". `app.testgen.prompt` asks for it and
#: the repaired suites use it throughout.
#:
#: Only an identifier-shaped token counts — no spaces, so a backticked UI label
#: like `Add to Cart` is not mistaken for a fixture name. That restriction is
#: what keeps the rule from arguing with prose.
_FIXTURE_REFERENCE = re.compile(r"`([A-Za-z][A-Za-z0-9_.-]*)`")

#: A step that waits out a real duration. A suite that sleeps is not a suite
#: anyone runs: fifteen real minutes per expiry case is a pipeline nobody keeps,
#: so the duration has to be reached by moving a clock rather than by waiting.
#:
#: Only an explicit wait verb with an explicit numeric duration counts, so
#: "advance the test clock past the fifteen-minute window" — which names the
#: mechanism and spells the number as a word — is silent either way.
_REAL_TIME_WAIT = re.compile(
    r"\b(?:wait|waits|waiting|sleep|sleeps|sleeping|pause|pauses|idle|"
    r"stay\s+idle|do\s+nothing)\b[^.]{0,40}?\b\d+\s*"
    r"(?:ms|milliseconds?|s|secs?|seconds?|mins?|minutes?|hours?|days?)\b",
    re.IGNORECASE,
)

#: Ways to reach a future moment without living through it. Any one of them
#: satisfies the real-time rule, including reading the duration from
#: configuration rather than hard-coding it.
_CLOCK_MECHANISMS = re.compile(
    r"\b(?:clock|freez(?:e|ing)|frozen|advance[sd]?|advancing|travel|"
    r"time[\s_-]?travel|fake[\s_-]?timers?|fakeclock|tick|offset|monkeypatch|"
    r"configur\w*|setting|threshold|window|simulat\w*|stub\w*|mock\w*)\b"
    # Snake-case fixture names are the usual way to name one of these, and a
    # plain word boundary misses them: "_" is a word character, so
    # `\bclock\b` never matches `frozen_clock` or `fake_timers`.
    r"|\b\w*_(?:clock|timers?|time|scheduler|fixture|stub|mock|double)\b",
    re.IGNORECASE,
)

#: An exact count asserted in an outcome: "exactly 20", "2 units", "5 rows".
#: A number that specific is normally seeded, and a result claiming one the
#: setup never mentions is the shape of "exactly 20 products" on a catalogue
#: nobody populated.
_EXACT_COUNT = re.compile(
    r"\bexactly\s+(\d+)\b"
    r"|\b(\d+)\s+(?:units?|items?|products?|lines?|rows?|results?|records?|"
    r"entries|cases?|requests?|charges?|orders?)\b",
    re.IGNORECASE,
)

#: How many words of `inference_reason` make an inference reviewable. A marked
#: inference is welcome — it is how uncertainty is supposed to travel — but
#: "inferred" or "see source" tells a reviewer nothing, and the whole value of
#: the marking is that someone can weigh it.
_MIN_INFERENCE_WORDS = 6


# --- the state-dependency rule, shared by both kinds of case ---------------------


#: Bare verb stems the qualifier list accepts *only* because their inflection
#: is optional - `block(?:ed)?`, `lock(?:ed|out)?`, `suspend(?:ed)?`,
#: `ban(?:ned)?`. Written with a capital and no inflection, these are far more
#: often part of a name than a state: a state reads "a blocked account", never
#: "a Block account".
#:
#: **Why this exists.** A real run was refused for depending on a state the
#: application does not have. The source named a product whose title contains a
#: capitalised "Block"; a case about that product matched `block(?:ed)?` on the
#: proper noun, and the gate then demanded a fixture for a state nothing in the
#: flow describes. The only way to satisfy it would have been to drop a
#: legitimate, evidence-grounded test - and a validator that cannot be
#: satisfied honestly is worse than one that stays quiet.
#:
#: Deliberately narrow. Only these four stems, only when capitalised, and only
#: when uninflected: `Blocked`, `blocked` and `block` all still match, so a
#: genuine state cannot hide behind a capital letter.
_PROPER_NOUN_STEMS = frozenset({"block", "lock", "suspend", "ban"})


def _is_proper_noun_qualifier(qualifier: str) -> bool:
    """Whether the matched qualifier is a name rather than a state.

    Capitalised *and* an uninflected stem from `_PROPER_NOUN_STEMS`. The
    inflected forms are untouched, which is what keeps this from loosening the
    rule: "a Blocked account" is still a state that needs a fixture.
    """
    written = qualifier.strip()
    if not written[:1].isupper():
        return False
    return written.casefold() in _PROPER_NOUN_STEMS


def state_dependency(requirement_text: str, *, supplies_a_value: bool) -> str | None:
    """The state `requirement_text` depends on and cannot produce, if any.

    Returns the matched phrase — "locked account", "suspended subscription",
    "archived repository" — for use as a diagnostic, or `None` when the text
    names no state that needs building. The phrase is whatever the artifact
    actually said, so the message generalizes with the rule instead of being
    drawn from a list of known scenarios.

    `supplies_a_value` drops matches whose qualifier describes the *input*
    rather than the system: "enter an invalid card number" needs a string, not
    a fixture, and a case that supplies one has already met the requirement.
    The distinction is what keeps this rule off ordinary negative-input cases,
    which are the bulk of any suite.

    Conservative by construction, in two ways that matter for a validator that
    must not reject correct work:

    * it reports a *possible* match only on recognized vocabulary, so an
      unfamiliar phrasing is silent rather than guessed at;
    * it reads only Latin-script words. A Tamil or Devanagari action is not
      forced through an English qualifier list, because a false "this needs a
      fixture" on text the rule cannot read is worse than no opinion;
    * it skips a qualifier that is a capitalised, uninflected stem, because
      that is a proper noun - see `_is_proper_noun_qualifier` for the run that
      made this necessary. A match is *skipped*, not returned, so a real state
      elsewhere in the same sentence is still reported.
    """
    if not _is_readable(requirement_text):
        return None
    for pattern in (_QUALIFIED_ENTITY, _OTHER_PARTY_DATA, _QUANTIFIED_ENTITY):
        for match in pattern.finditer(requirement_text):
            qualifier = (
                match.groupdict().get("qualifier") or match.groupdict().get("qualifier2") or ""
            )
            if supplies_a_value and _normalize(qualifier) in _VALUE_SHAPED_QUALIFIERS:
                continue
            # A capitalised, uninflected stem is a name, not a state - see
            # `_is_proper_noun_qualifier`. Skipped rather than returned, so a
            # genuine state later in the same text is still found.
            if _is_proper_noun_qualifier(qualifier):
                continue
            return re.sub(r"\s+", " ", match.group(0)).strip()
    return None


# --- advisory checks: real signals a validator cannot prove ----------------------


def real_time_problems(requirement_text: str, evidence: str) -> str | None:
    """A wait on the wall clock that nothing offers to simulate.

    Returns the offending phrase, or `None`. An error rather than a warning
    because it is decidable: the case says it waits a stated duration and
    names no clock, configuration, stub or simulation anywhere, so running it
    really does cost that duration.
    """
    if not _is_readable(requirement_text):
        return None
    match = _REAL_TIME_WAIT.search(requirement_text)
    if match is None or _CLOCK_MECHANISMS.search(evidence):
        return None
    return re.sub(r"\s+", " ", match.group(0)).strip()


def unsupported_counts(expected_result: str, established: str) -> list[str]:
    """Exact counts asserted in an outcome that the setup never mentions.

    A warning, not an error. The number may be legitimately derivable — a
    total, a sum, a value the source fixes — so this cannot be proved wrong
    from the artifact. It is still worth saying: an outcome claiming "exactly
    20 products" over a catalogue nothing populated is the classic test that
    passes or fails on whatever data happens to be there.
    """
    if not _is_readable(expected_result):
        return []
    found: list[str] = []
    for first, second in _EXACT_COUNT.findall(expected_result):
        number = first or second
        if not re.search(rf"\b{re.escape(number)}\b", established):
            found.append(number)
    return found


def thin_inferences(refs: Iterable[object]) -> list[str]:
    """Inferred citations whose reason is too thin for a human to weigh.

    A marked inference is welcome: it is how uncertainty is supposed to reach
    a reviewer. The marking only works if the reason says what was concluded
    and why, so a one-word placeholder defeats the mechanism it appears to
    satisfy. A warning, because "long enough" is a proxy for "reviewable" and
    not the thing itself.
    """
    thin: list[str] = []
    for ref in refs:
        confidence = getattr(getattr(ref, "confidence", None), "value", None)
        if confidence != "inferred":
            continue
        reason = (getattr(ref, "inference_reason", None) or "").strip()
        if len(reason.split()) < _MIN_INFERENCE_WORDS:
            thin.append(getattr(ref, "segment_id", "?"))
    return thin


#: An address in a value or a precondition. Deliberately shape-based and
#: domain-agnostic — `local@host.tld` is the whole of what it recognizes — so
#: no rule here knows or cares which domains a project uses. A rule that
#: learned one project's domains would stop working on the next project's.
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def _addresses(text: str) -> set[str]:
    """Every address in `text`, in the form the application would store it.

    Lowercased and trimmed, because that is what "the same account" means for
    an address, and because a case whose whole subject is normalization
    supplies `"  User@Example.com  "` deliberately. Comparing raw would make
    the padded value the test exists to exercise look like a different
    account.
    """
    return {match.group(0).strip().lower() for match in _EMAIL.finditer(text)}


def credential_problems(case: QATestCase) -> Iterator[tuple[str, int, str, Severity]]:
    """Addresses a step uses that its preconditions never established.

    Yields `(kind, step_index, detail, severity)`.

    The most-repeated defect in this project's history, and the one that was
    hand-corrected case by case: a fixture seeded with one address and a step
    signing in with another. Nothing caught it, because every individual field
    was valid — the account simply did not exist, so the case tested the
    "unknown address" path while claiming to test something else, and could
    pass for the wrong reason.

    Two tiers, because the two situations differ in how certain they are:

    * **error** — the step *names* a fixture, that fixture's own precondition
      establishes an address, and the step supplies a different one. The case
      contradicts itself outright: it says "use this fixture" and then uses
      something else.
    * **warning** — the step supplies an address the preconditions never
      mention, where they do mention others. Usually the same defect, but a
      step may legitimately introduce a new address: a registration case
      types one that must *not* exist yet. So it is surfaced, not blocked.

    Silent when the preconditions name no address at all. A case whose setup
    is about products and whose step types a user's address has nothing to
    contradict, and demanding that every address be pre-declared would reject
    ordinary input cases.
    """
    seeded = _addresses(" ".join(case.preconditions))
    if not seeded:
        return

    for index, step in enumerate(case.steps):
        if not step.test_data:
            continue
        used = _addresses(step.test_data)
        unseeded = sorted(used - seeded)
        if not unseeded:
            continue

        # Does the step name a fixture whose own line seeds a different address?
        contradicted: str | None = None
        for identifier in _FIXTURE_REFERENCE.findall(step.action):
            lines = [line for line in case.preconditions if identifier.lower() in line.lower()]
            for_fixture = _addresses(" ".join(lines))
            if for_fixture and not (used & for_fixture):
                contradicted = identifier
                break

        if contradicted is not None:
            yield (
                "fixture_credential_mismatch",
                index,
                (
                    f"the step acts as fixture {contradicted!r}, whose "
                    f"preconditions establish {sorted(for_fixture)}, but supplies "
                    f"{unseeded}. The account the step signs in with does not "
                    "exist, so the case exercises the unknown-credentials path "
                    "rather than what it claims to test. Use the fixture's own "
                    "credentials, or seed the ones the step uses."
                ),
                Severity.ERROR,
            )
        else:
            yield (
                "unseeded_credential_value",
                index,
                (
                    f"the step supplies {unseeded}, which the preconditions never "
                    f"establish — they establish {sorted(seeded)}. If the step means "
                    "the seeded account, use its address; if it means a new one, say "
                    "so in `preconditions` (a registration case needs the address "
                    "*not* to exist, and that is worth stating)."
                ),
                Severity.WARNING,
            )


# --- QA cases --------------------------------------------------------------------


def _case_supplies_a_value_elsewhere(case: QATestCase, step: QATestStep) -> bool:
    """Whether the case defines *this step's* input outside the step itself.

    **This used to be wrong, and wrong in the expensive direction.** It took no
    `step`, and its first clause was `if case.preconditions: return True` -
    while its docstring said "a precondition naming the data". So any
    precondition, about anything, switched this check off for every step of the
    case. "Account is in a locked state" silenced the input requirement on a
    password field, and six of the ten CampusOne problems of 2026-10-24 could
    be erased by writing one precondition.

    The decision now lives in `app.testgen.step_inputs.step_input_is_defined`,
    which asks it per step: the step's own `test_data`, the case's, a
    precondition that both states a value *and* is about this step's input, or
    a sibling step's value. Only the precondition clause was narrowed; the
    others keep this function's original leniency, because the contract does
    ask that the value exist somewhere a reader can find it rather than that
    every step repeat it.
    """
    return step_input_is_defined(case, step)


def _step_problems(
    case: QATestCase, case_index: int, step_index: int, step: QATestStep
) -> Iterator[QualityProblem]:
    path = f"qa[{case_index}].steps[{step_index}]"

    value = step.test_data
    if value is not None:
        # The action claims something about its own input; the value must
        # actually carry it. The title is included because a case titled
        # "rejects an email with surrounding spaces" makes the same claim.
        claim_text = f"{case.title} {step.action}"
        for pattern, holds, detail in _INPUT_CLAIMS:
            if pattern.search(claim_text) and not holds(value):
                yield QualityProblem(
                    path=path,
                    test_id=case.test_id,
                    kind="test_data_contradicts_action",
                    detail=f"{detail} The value supplied was {value!r}.",
                )
        return

    # No value supplied. That is correct for a click, and wrong for a step
    # that consumes an input nothing else defines.
    # An action this module cannot read gets no verdict: see `_LATIN_LETTER`.
    if not _is_readable(step.action) or not _DATA_VERBS.search(step.action):
        return
    # ... and correct for a step that only looks at something, whatever nouns
    # it uses on the way: see `_INSPECTION_ACTION`.
    if _INSPECTION_ACTION.match(step.action):
        return
    # ... and correct for a step whose whole point is to submit nothing: see
    # `_supplies_no_input`.
    if _supplies_no_input(step.action):
        return
    if _INLINE_VALUE.search(step.action):
        return
    if _case_supplies_a_value_elsewhere(case, step):
        return
    yield QualityProblem(
        path=path,
        test_id=case.test_id,
        kind="missing_test_data",
        detail=(
            f"the action {step.action!r} consumes an input, but `test_data` is "
            "null and neither the action nor the case's `preconditions` define "
            "a value. Put the value in `test_data`, or state it in "
            "`preconditions` — do not leave it to the reader."
        ),
    )


def fixture_reference_problems(
    referenced: Iterable[tuple[str, str]], defined_in: str
) -> Iterator[tuple[str, str]]:
    """Backticked identifiers used somewhere that `defined_in` never defines.

    Yields `(identifier, where)` pairs. Comparison is case-insensitive and by
    substring, so a precondition that seeds "`primary_record` with status
    active" satisfies a step acting on "`primary_record`" — the rule asks that
    the name be accounted for, not that it be written identically.

    The defect this catches is the artifact disagreeing with itself: a step
    acting on `record_a` while the preconditions seed `primary_record` is a
    test nobody can run, and no domain knowledge is needed to see it.
    """
    haystack = defined_in.lower()
    for identifier, where in referenced:
        if identifier.lower() not in haystack:
            yield identifier, where


#: An outcome that turns on words the application shows. The nouns are the
#: things a page renders text into and the verbs are the ways a case says so,
#: and either alone is enough, because "the banner says ..." and "the error
#: message is ..." are the same kind of claim phrased from opposite ends.
#:
#: This pattern only *opens* the question. On its own it would fire on half the
#: suites ever written, so nothing is reported unless the segments the case
#: cites turn out to contain the words the outcome is paraphrasing.
_TEXTUAL_OUTCOME = re.compile(
    r"\b(says?|stat(?:es?|ing)|reads?|mentions?|shows?|displays?|indicat(?:es?|ing)"
    r"|includ(?:es?|ing)|contains?|lists?|reports?|labell?ed|spells?"
    r"|wording|message|text|label|description|heading|title|caption|notice"
    r"|warning|copy|prompt|placeholder|error)\b",
    re.IGNORECASE,
)

#: A literal the case already quoted. Its presence ends the question: the case
#: carries the text, which is all this check asks for.
_QUOTED_LITERAL = re.compile(r"[\"'\u2018\u201c]([^\"'\u2019\u201d]{2,200})[\"'\u2019\u201d]")

#: Words that carry no content for the overlap test. Deliberately short: a
#: longer list would start deciding which nouns matter, and the overlap
#: threshold is what makes the check precise, not the stop list.
_FUNCTION_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "must",
        "no",
        "not",
        "of",
        "off",
        "on",
        "one",
        "or",
        "should",
        "some",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "to",
        "too",
        "was",
        "were",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)

#: How many content words an evidence phrase must share with the outcome before
#: the two are treated as the same claim, and how long a window may be. Two is
#: the lowest threshold that is not a coincidence *given* that the outcome has
#: already said it is about text, and ten words is about the length of a
#: sentence a page shows.
_OVERLAP_REQUIRED = 2
_WINDOW_WORDS = 10

#: The language-neutral path's threshold: how many consecutive words an outcome
#: and its evidence must share **verbatim**, and how many of them must carry
#: meaning. Three words in a row is already unlikely by chance, and requiring
#: two of them to be content words keeps "is on the" from counting.
_VERBATIM_RUN_WORDS = 3
_VERBATIM_RUN_CONTENT = 2

#: One word, for comparison: a run of non-space characters, with punctuation
#: trimmed off each end by `_fold`. Deliberately not `\w+`, which does not
#: match a Unicode combining mark and so splits a Devanagari or Arabic word at
#: every vowel sign - the check would then be comparing fragments of words. A
#: script that does not separate words with spaces is a limit of this approach,
#: stated in `lost_exact_text`.
_WORD = re.compile(r"\S+")

#: Punctuation that may sit at either end of a word without belonging to it,
#: across the scripts segments arrive in - Latin, CJK and Indic sentence marks
#: included.
_EDGE_PUNCTUATION = (
    ".,;:!?*|/"
    + chr(34)
    + chr(39)
    + chr(92)
    + "()[]{}-"
    + "\u2018\u2019\u201c\u201d"  # curly quotes
    + "\u3001\u3002"  # ideographic comma and full stop
    + "\uff0c\uff1a\uff1b\uff01\uff1f"  # fullwidth punctuation
    + "\u0964\u0965"  # devanagari danda and double danda
)


def _fold(word: str) -> str:
    """One word, normalised for comparison in any script.

    NFKC then `casefold`: NFKC so that a composed and a decomposed form of the
    same word compare equal and full-width digits match their ASCII forms, and
    `casefold` rather than `lower` because it is the case-insensitive
    comparison Unicode defines - it is what makes `STRASSE` and `stra\u00dfe` the
    same word, and `lower` does not.
    """
    return unicodedata.normalize("NFKC", word).casefold().strip(_EDGE_PUNCTUATION)


def _words(text: str) -> list[str]:
    """Every word of `text`, folded, in order."""
    return [folded for raw in _WORD.findall(text) if (folded := _fold(raw))]


def _carries_meaning(word: str) -> bool:
    """Whether one folded word is content rather than grammar.

    Two rules, because one would be a rule about English. A word of three
    characters or more counts unless the function-word list knows it - and that
    list only ever *widens* what counts as content, since a word it has never
    heard of is treated as meaningful. Below three characters a word still
    counts when it is written in a script that puts a word in one or two
    characters: `在庫` is a noun, and judging it by the length of an English
    article would discard it.
    """
    if word in _FUNCTION_WORDS:
        return False
    if len(word) >= 3:
        return True
    return any(unicodedata.east_asian_width(char) in {"W", "F"} for char in word)


def _content_words(text: str) -> list[str]:
    """The words of `text` that carry meaning, folded, in order."""
    return [word for word in _words(text) if _carries_meaning(word)]


def lost_exact_text(case: QATestCase, cited_text: Iterable[str]) -> tuple[str, str] | None:
    """The phrase a case's own evidence states and its outcome only paraphrases.

    Returns `(outcome, phrase)`, or `None`. The outcome must quote nothing -
    a case that quotes its text has done what rule 27 asks - and then one of
    two signals has to fire:

    1. **Verbatim, any language.** The outcome and a segment it cites share a
       run of `_VERBATIM_RUN_WORDS` consecutive words, `_VERBATIM_RUN_CONTENT`
       of them carrying meaning. Nothing about this is English: it is the same
       words in the same order in both places, folded through NFKC and
       `casefold`, so it reads Greek, German and Japanese exactly as well.
    2. **A stated textual claim.** The outcome says in English that it is about
       text the application shows (`_TEXTUAL_OUTCOME`), and a short window of
       the cited text shares `_OVERLAP_REQUIRED` distinct content words with
       it. The looser threshold is affordable only because the outcome has
       already declared what kind of claim it is making - which is why this
       path needs the vocabulary and the first does not.

    What both are for is the line between "this outcome is unverifiable and the
    words were there all along" and "this outcome is unverifiable because
    nobody wrote the words down". The first is an avoidable omission at
    generation; the second is a limit of the source, and reporting it would be
    noise. Nothing is invented either way: the phrase returned is lifted
    verbatim from a segment the case already cites, as a hint for a human or a
    repair, and this module never writes it into the case.

    A destination or an element-state outcome ("the user lands on `cart.html`",
    "the Save button is visible") shares no verbatim run with its evidence and
    makes no textual claim, so it is left alone - quoting page text is not the
    standard those are held to.

    **The residual limit**, stated rather than hidden: a non-English outcome
    that paraphrases its evidence *loosely* - sharing the words but not a run
    of three - is not reported, because the only signal left would be lexical
    overlap, and at that strength it fires on outcomes about data changes and
    navigation as readily as on text. That is a missed finding, never a false
    one.
    """
    outcome = case.expected_result
    if _QUOTED_LITERAL.search(outcome):
        return None

    spoken = _TEXTUAL_OUTCOME.search(outcome) is not None
    wanted = set(_content_words(outcome))

    for text in cited_text:
        verbatim = _verbatim_run(text, outcome)
        if verbatim is not None:
            return outcome, verbatim
        if spoken and len(wanted) >= _OVERLAP_REQUIRED:
            phrase = _shared_phrase(text, wanted)
            if phrase is not None:
                return outcome, phrase
    return None


def _verbatim_run(text: str, outcome: str) -> str | None:
    """The longest run of words `text` and `outcome` share, verbatim.

    Language-neutral by construction: it compares folded words in order and
    knows nothing about what any of them mean. Longest first, so the phrase
    handed back is the most of the sentence the case was paraphrasing.
    """
    matches = list(_WORD.finditer(text))
    folded = [_fold(match.group()) for match in matches]
    spoken = _words(outcome)
    if len(folded) < _VERBATIM_RUN_WORDS or len(spoken) < _VERBATIM_RUN_WORDS:
        return None

    longest = min(len(folded), len(spoken))
    for size in range(longest, _VERBATIM_RUN_WORDS - 1, -1):
        wanted = {tuple(spoken[start : start + size]) for start in range(len(spoken) - size + 1)}
        for start in range(len(folded) - size + 1):
            run = tuple(folded[start : start + size])
            if run not in wanted:
                continue
            carrying = sum(1 for word in run if _carries_meaning(word))
            if carrying < _VERBATIM_RUN_CONTENT:
                continue
            span = text[matches[start].start() : matches[start + size - 1].end()]
            return span.strip().strip(_EDGE_PUNCTUATION)
    return None


def _shared_phrase(text: str, wanted: set[str]) -> str | None:
    """A short run of `text` sharing `_OVERLAP_REQUIRED` words with `wanted`.

    A window over the words rather than a split on punctuation: the text a case
    cites is not written in sentences, and the point is to hand back something
    short enough to quote.
    """
    matches = list(_WORD.finditer(text))
    words = [_fold(match.group()) for match in matches]
    hits = [position for position, word in enumerate(words) if word in wanted]

    def distinct(first: int, last: int) -> int:
        """How many *different* wanted words the window `[first, last]` holds.

        Distinct, because evidence that repeats one noun the outcome also uses
        is one coincidence seen twice, not two words in common.
        """
        return len({words[position] for position in hits if first <= position <= last})

    # The most of `wanted` a window can hold, and the shortest window holding
    # that many: a phrase sharing three words with the outcome is a better
    # quote than a two-word fragment of it, and the shortest such run is the
    # one a person would actually copy.
    best: tuple[int, int] | None = None
    best_rank: tuple[int, int] | None = None
    for start_position in hits:
        for end_position in hits:
            if end_position < start_position or end_position - start_position >= _WINDOW_WORDS:
                continue
            covered = distinct(start_position, end_position)
            if covered < _OVERLAP_REQUIRED:
                continue
            rank = (-covered, end_position - start_position)
            if best_rank is None or rank < best_rank:
                best, best_rank = (start_position, end_position), rank
    if best is None:
        return None
    first_match, last_match = matches[best[0]], matches[best[1]]
    span = text[first_match.start() : last_match.end()]
    return span.strip().strip(_EDGE_PUNCTUATION)


def _semantic_problems(
    case: QATestCase, index: int, *, require_completeness: bool = False
) -> Iterator[QualityProblem]:
    """Section 3's completeness, split by what absence actually costs.

    See `app.testgen.semantics` for where the line is drawn and why it is not
    "the guardrail lists the field". One defect blocks, because a case with no
    assertion has no objectively verifiable outcome and so cannot be executed
    as written - which is the bar `check_quality` has always held. The rest are
    findings: the case runs, it is simply thinner than it should be, and a
    validator that rejected a runnable suite over a missing `test_level` would
    be teaching people to route around the gate.
    """
    path = f"qa[{index}]"
    if missing_assertions(case):
        yield QualityProblem(
            path=f"{path}.assertions",
            test_id=case.test_id,
            kind="missing_assertions",
            severity=Severity.ERROR if require_completeness else Severity.WARNING,
            detail=(
                "the case asserts nothing: `expected_result` is prose for a "
                "reader, and `assertions` is what says how the outcome is "
                "verified. Give it at least one assertion with its "
                "`verification_method`, or mark the case exploratory if the "
                "outcome is genuinely not yet known."
            ),
        )

    if unsupported_explicit_claim(case):
        yield QualityProblem(
            path=f"{path}.behavior_support",
            test_id=case.test_id,
            kind="unsupported_behavior_support",
            detail=(
                "the case calls its expected result `explicit`, but every "
                "segment it cites is held `inferred` - so the source does not "
                "state this outcome. `derived` is the honest value when the "
                "expectation follows from the evidence rather than being "
                "stated by it."
            ),
        )

    if require_completeness and case.behavior_support is None:
        yield QualityProblem(
            path=f"{path}.behavior_support",
            test_id=case.test_id,
            kind="missing_behavior_support",
            detail=(
                "nothing says what kind of claim this expected result is. Set "
                "`behavior_support`: `explicit` when the source states the "
                "outcome, `derived` when it follows from something stated, "
                "`exploratory` when the case exists to find out, or "
                "`clarification_required` when a human must answer first."
            ),
        )

    # **Blocking during generation, a warning everywhere else.** They were
    # warning-only, and a real run showed what that is worth: v18 produced
    # fifteen cases with `application_area` and `test_level` null on every one
    # and `risk` null on all six marked critical or high - the same three fields
    # the prompt has asked for since v6. A finding the model can ignore is a
    # finding the model ignores. Each is derivable from the case and the
    # approved flow without inventing anything: which area of the application
    # it belongs to, what level it exercises, and - for a case claiming
    # urgency - why. A case that cannot justify urgency has the honest option
    # of not claiming it.
    for field, why in thin_fields(case):
        yield QualityProblem(
            path=f"{path}.{field}",
            test_id=case.test_id,
            kind=f"thin_{field}",
            detail=why,
            severity=Severity.ERROR if require_completeness else Severity.WARNING,
        )


def _qa_case_problems(
    case: QATestCase,
    index: int,
    cited_text: Iterable[str] = (),
    *,
    require_completeness: bool = False,
) -> Iterator[QualityProblem]:
    yield from _unrun_status_problem(case, f"qa[{index}]")
    yield from _semantic_problems(case, index, require_completeness=require_completeness)
    for step_index, step in enumerate(case.steps):
        yield from _selector_target_problem(case, index, step_index, step)

    for step_index, step in enumerate(case.steps):
        yield from _step_problems(case, index, step_index, step)

    # A step that names a fixture must name one the case established. The
    # preconditions are the only place a QA case can establish one, so they
    # are the whole of the definition scope.
    referenced: list[tuple[str, str]] = []
    for step_index, step in enumerate(case.steps):
        for text, field in ((step.action, "action"), (step.test_data or "", "test_data")):
            referenced.extend(
                (identifier, f"steps[{step_index}].{field}")
                for identifier in _FIXTURE_REFERENCE.findall(text)
            )
    # An outcome may name a fixture too, and asserting on a record the case
    # never established is the same defect seen from the other end.
    referenced.extend(
        (identifier, "expected_result")
        for identifier in _FIXTURE_REFERENCE.findall(case.expected_result)
    )
    for identifier, where in fixture_reference_problems(referenced, " ".join(case.preconditions)):
        yield QualityProblem(
            path=f"qa[{index}].{where}",
            test_id=case.test_id,
            kind="undefined_fixture_reference",
            detail=(
                f"the step acts on fixture {identifier!r}, which the case's "
                "`preconditions` never establish. Seed it in `preconditions`, or "
                "name the fixture that is actually seeded — a step and a setup "
                "that disagree describe a test nobody can run."
            ),
        )

    # Credentials a step uses must be the ones its own setup established.
    for kind, step_index, detail, severity in credential_problems(case):
        yield QualityProblem(
            path=f"qa[{index}].steps[{step_index}].test_data",
            test_id=case.test_id,
            kind=kind,
            detail=detail,
            severity=severity,
        )

    # A warning, not an error, and deliberately so - this was reconsidered
    # after the v3 run reported two of them and held. The check reads a
    # paraphrase against its evidence and cannot *prove* the case was wrong:
    # the author may have had a reason, and a finding a validator cannot prove
    # must neither reject a suite nor spend the one repair call a run can
    # afford on a judgement. Fifteen sound cases are not worth losing to two
    # paraphrases.
    #
    # What changed instead is that the finding now *reaches* the repair when
    # one is happening anyway: `app.testgen.service` hands the advisory
    # findings to the repair prompt alongside the blocking ones, so a
    # paraphrase is corrected at no extra provider call. Rule 27 asks the
    # generator for the text; this says when it did not supply text its own
    # evidence was carrying.
    if (found := lost_exact_text(case, cited_text)) is not None:
        outcome, phrase = found
        yield QualityProblem(
            path=f"qa[{index}].expected_result",
            test_id=case.test_id,
            kind="lost_exact_text",
            detail=(
                f"{outcome!r} turns on text the application shows but quotes "
                f"none, while a segment this case cites says {phrase!r}. Quote "
                "the exact text the case checks (rule 27) - a paraphrase cannot "
                "be verified against a page, and nothing downstream may supply "
                "the wording on the case's behalf. If the evidence carries no "
                "exact wording, assert something it does establish instead of "
                "inventing a literal."
            ),
            severity=Severity.WARNING,
        )

    normalized_result = _normalize(case.expected_result)
    if _is_readable(normalized_result) and any(
        pattern.match(normalized_result) for pattern in _VAGUE_RESULTS
    ):
        yield QualityProblem(
            path=f"qa[{index}].expected_result",
            test_id=case.test_id,
            kind="vague_expected_result",
            detail=(
                f"{case.expected_result!r} states no observable outcome. Name the "
                "value, message, state change or status the case asserts. If the "
                "source does not establish one, cite the segment as `inferred` "
                "with an `inference_reason` rather than asserting vaguely."
            ),
        )

    # State-dependent scenarios need a reproducible route to the state. The
    # outcome fields are excluded: a case that *causes* a lockout is not a case
    # that *requires* a locked account.
    requirement_text = " ".join([case.title, *case.preconditions, *(s.action for s in case.steps)])
    # Where a route to the state may be stated: the preconditions and the data
    # the steps type. Read with the full mechanism vocabulary, because "via the
    # admin screen" is a legitimate way to say how a precondition is reached.
    evidence = " ".join([*case.preconditions, *(step.test_data or "" for step in case.steps)])
    # A case whose own ordered steps *build* the state it needs is reproducible
    # by construction - "create a record", "archive that record", "open the
    # archived record" needs no fixture, and a tester following the steps in
    # order arrives at the state. Read with `_SETUP_ACTIONS` rather than the
    # full vocabulary: an action naming the admin API is usually exercising it,
    # not setting anything up.
    #
    # Ordering is deliberately not modelled. Whether the setup step precedes
    # the one relying on it is a coherence question other checks own, and the
    # rule here asks only whether a route to the state exists in the case.
    builds_its_own_state = any(_SETUP_ACTIONS.search(step.action) for step in case.steps)
    depends_on = state_dependency(
        requirement_text, supplies_a_value=any(step.test_data for step in case.steps)
    )
    if (
        depends_on is not None
        and not _SETUP_MECHANISMS.search(evidence)
        and not builds_its_own_state
    ):
        yield QualityProblem(
            path=f"qa[{index}].preconditions",
            test_id=case.test_id,
            kind="unreproducible_precondition",
            detail=(
                f"the case depends on a {depends_on!r} state, but nothing says how "
                "that state is produced. State the fixture, seed, configuration, "
                "simulation or mock a tester or CI job uses to establish it — do "
                "not assume it exists, and do not name a real production record."
            ),
        )

    # Waiting out a real duration: an error, because the cost is certain.
    if phrase := real_time_problems(requirement_text, " ".join(case.preconditions)):
        yield QualityProblem(
            path=f"qa[{index}].steps",
            test_id=case.test_id,
            kind="real_time_dependency",
            detail=(
                f"the case waits out a real duration ({phrase!r}) and names no way "
                "to reach that moment without it. Advance a test clock, read the "
                "interval from configuration, or simulate the expiry — a suite "
                "that sleeps is a suite nobody runs."
            ),
        )

    # Advisory from here down: real signals, not provable from the artifact.
    established = " ".join(
        [
            *case.preconditions,
            *(s.action for s in case.steps),
            *(s.test_data or "" for s in case.steps),
        ]
    )
    for number in unsupported_counts(case.expected_result, established):
        yield QualityProblem(
            path=f"qa[{index}].expected_result",
            test_id=case.test_id,
            kind="unsupported_exact_count",
            detail=(
                f"the expected result asserts an exact count of {number}, which "
                "neither the preconditions nor any step establishes. If the number "
                "is seeded, say so in `preconditions`; if it is derived, say what "
                "from. Otherwise the case passes or fails on whatever data happens "
                "to be present."
            ),
            severity=Severity.WARNING,
        )

    for segment_id in thin_inferences(case.source_refs):
        yield QualityProblem(
            path=f"qa[{index}].source_refs",
            test_id=case.test_id,
            kind="thin_inference_reason",
            detail=(
                f"the citation of {segment_id} is marked `inferred` but its "
                "`inference_reason` is too short to review. Say what was concluded "
                "and why, so a human can weigh the inference rather than take it "
                "on trust."
            ),
            severity=Severity.WARNING,
        )


# --- developer cases ------------------------------------------------------------


#: A target that is a selector rather than the name of a control. Conservative
#: and deliberately narrow: an id, a class, an attribute selector or an XPath.
#: Naming a control "Credit card:" matches nothing here, which is the point.
_SELECTOR_SHAPED = re.compile(
    r"""^\s*(?:
        \#[A-Za-z][\w-]*
      | \.[A-Za-z][\w-]*
      | [a-z]+\[[^\]]+\]
      | \[[a-z-]+=["'][^"']*["']\]
      | //.+
      | role=\w+\[
      | (?:css|xpath|text)=
    )""",
    re.VERBOSE,
)


def _selector_target_problem(
    case: QATestCase, index: int, step_index: int, step: QATestStep
) -> Iterator[QualityProblem]:
    """A step whose target is a selector rather than a control.

    A warning rather than an error, because a selector *can* be legitimate: a
    specification that states `input[name='email']` outright has given one, and
    the conversion reads literal selectors out of cited segments for exactly
    that reason. What it must not be is a selector the case invented to look
    automatable - which a validator cannot tell from the other kind, so it says
    so and leaves the judgement to a reviewer.
    """
    if step.target is None or not _SELECTOR_SHAPED.search(step.target):
        return
    yield QualityProblem(
        path=f"qa[{index}].steps[{step_index}].target",
        test_id=case.test_id,
        kind="selector_shaped_target",
        detail=(
            f"the target {step.target!r} reads as a selector rather than the "
            "name of a control. A target names what the step acts on - the "
            "control as the approved flow labels it - and whether it can be "
            "found is decided against the evidence. If a source really states "
            "this selector, the citation is where it belongs."
        ),
        severity=Severity.WARNING,
    )


def _unrun_status_problem(case: QATestCase | UnitTestCase, path: str) -> Iterator[QualityProblem]:
    """A case in a stored suite may only say it has not been run.

    Blocking, unlike the advisory checks, because this one is not a judgement:
    nothing in this pipeline executes a test case, so a status other than
    `NOT_RUN` cannot have come from watching one run. Letting it through would
    put a passing test nobody ran into an approved artifact, and every count
    taken from that artifact afterwards would be wrong.

    Unreachable by a compliant generation: the field defaults to `NOT_RUN`, so
    a model that does not mention it cannot fail here.
    """
    if case.status is not ExecutionStatus.NOT_RUN:
        yield QualityProblem(
            path=f"{path}.status",
            test_id=case.test_id,
            kind="unfounded_execution_status",
            detail=(
                f"the case reports status {case.status.value!r}, which only "
                "something that watched it run may say. A written case has not "
                "been executed: leave `status` unset so it reads NOT_RUN. "
                "Conversion, runner compatibility and execution readiness are "
                "three other questions, and none of them is a result."
            ),
        )


def _unit_grounding_problems(
    case: UnitTestCase,
    index: int,
    cited_text: Iterable[str] = (),
    *,
    require_completeness: bool = False,
) -> Iterator[QualityProblem]:
    """Section 4's "do not manufacture a runnable unit test", as far as it is
    decidable.

    Both findings are warnings, and the reason is worth stating. No ingestion
    modality is source code, so nothing here can confirm that a function
    exists - but `component`, `function_under_test` and `framework` are
    *required* by `UnitTestCase`, so naming them is not a choice the model made
    and cannot fairly be held against the suite. See
    `app.testgen.semantics` for the contract change that would let a developer
    case say "not yet grounded" instead.

    What is left is genuinely checkable: a value the case claims the code
    returns which appears in none of its own evidence, and a file path, which
    is optional and so was chosen.
    """
    path = f"developer[{index}]"
    if require_completeness and claims_inspection(case):
        yield QualityProblem(
            path=f"{path}.grounding",
            test_id=case.test_id,
            kind="unverifiable_grounding_claim",
            detail=(
                "the case says `grounding: inspected`, and nothing this "
                "project ingests is source code - no segment can establish "
                "that an implementation was read. Use `discovery_required` "
                "and name the symbols as targets to confirm, which is what "
                "they are."
            ),
        )

    invented = invented_literal_expectations(case, cited_text)
    if invented:
        shown = ", ".join(repr(value) for value in invented[:3])
        yield QualityProblem(
            path=f"{path}.assertions",
            test_id=case.test_id,
            kind="invented_expected_value",
            detail=(
                f"the assertions claim the code returns {shown}, which appears "
                "in none of the segments this case cites. An exact output is "
                "either stated by the source or has been invented; assert the "
                "behaviour the evidence establishes instead."
            ),
            severity=Severity.WARNING,
        )

    if claims_a_source_path(case):
        yield QualityProblem(
            path=f"{path}.file_path_hint",
            test_id=case.test_id,
            kind="ungrounded_source_path",
            detail=(
                f"the case names the file {case.file_path_hint!r}, and no "
                "source this project ingests is code, so no segment can "
                "establish that the path exists. `file_path_hint` is optional: "
                "leave it unset rather than guessing a repository layout."
            ),
            severity=Severity.WARNING,
        )


def _unit_case_problems(
    case: UnitTestCase,
    index: int,
    cited_text: Iterable[str] = (),
    *,
    require_completeness: bool = False,
) -> Iterator[QualityProblem]:
    yield from _unrun_status_problem(case, f"developer[{index}]")
    yield from _unit_grounding_problems(
        case, index, cited_text, require_completeness=require_completeness
    )

    # `function_under_test` is optional since the grounding field landed, so a
    # case that inspected nothing contributes no name here.
    defined = " ".join([*case.setup, *case.mocks_needed, case.function_under_test or ""])

    # The same self-consistency rule the QA path applies, against the scope a
    # developer case has: `setup` and `mocks_needed` are where it builds things.
    referenced = [
        (identifier, f"assertions[{assertion_index}]")
        for assertion_index, assertion in enumerate(case.assertions)
        for identifier in _FIXTURE_REFERENCE.findall(assertion)
    ]
    for identifier, where in fixture_reference_problems(referenced, defined):
        yield QualityProblem(
            path=f"developer[{index}].{where}",
            test_id=case.test_id,
            kind="undefined_fixture_reference",
            detail=(
                f"the assertion names fixture {identifier!r}, which neither `setup` "
                "nor `mocks_needed` builds. Build it, or assert against the one "
                "the case actually sets up."
            ),
        )

    for assertion_index, assertion in enumerate(case.assertions):
        path = f"developer[{index}].assertions[{assertion_index}]"

        if placeholder := _PLACEHOLDERS.search(assertion):
            yield QualityProblem(
                path=path,
                test_id=case.test_id,
                kind="placeholder_expected_value",
                detail=(
                    f"the assertion {assertion!r} is still holding the placeholder "
                    f"{placeholder.group(0)!r}. Assert the concrete value the source "
                    "establishes, or drop the case."
                ),
            )

        for symbol in _EXPECTED_SYMBOL.findall(assertion):
            if symbol not in defined:
                yield QualityProblem(
                    path=path,
                    test_id=case.test_id,
                    kind="undefined_expected_value",
                    detail=(
                        f"the assertion compares against {symbol!r}, which nothing in "
                        "`setup` or `mocks_needed` defines. Give it a value in "
                        "`setup` — e.g. \"expectedTotal = Decimal('1000.00')\" — or "
                        "inline the literal in the assertion."
                    ),
                )

        if any(pattern.match(_normalize(assertion)) for pattern in _NON_ACTIONABLE_ASSERTIONS):
            yield QualityProblem(
                path=path,
                test_id=case.test_id,
                kind="non_actionable_assertion",
                detail=(
                    f"the assertion {assertion!r} asserts nothing checkable. Compare a "
                    "call's result against an expected value, or assert the specific "
                    "state change the source establishes."
                ),
            )

    # A state-dependent unit case needs its state built too, and a unit case
    # builds it in `setup` or replaces it in `mocks_needed`.
    requirement_text = " ".join(
        part for part in (case.title, case.component, case.function_under_test) if part
    )
    evidence = " ".join([*case.setup, *case.mocks_needed])
    # A unit case supplies its own inputs in `setup`, so the value-shaped
    # exemption does not apply: there is no typed value to stand in for a state.
    depends_on = state_dependency(requirement_text, supplies_a_value=False)
    if depends_on is not None and not _SETUP_MECHANISMS.search(evidence):
        yield QualityProblem(
            path=f"developer[{index}].setup",
            test_id=case.test_id,
            kind="unreproducible_precondition",
            detail=(
                f"the case depends on a {depends_on!r} state, but `setup` and "
                "`mocks_needed` do not build or replace it. Name the fixture, "
                "factory, stub or mock that puts the unit in that state."
            ),
        )

    if phrase := real_time_problems(" ".join(case.setup), evidence):
        yield QualityProblem(
            path=f"developer[{index}].setup",
            test_id=case.test_id,
            kind="real_time_dependency",
            detail=(
                f"`setup` waits out a real duration ({phrase!r}). A unit test has "
                "no excuse for it: advance a clock, inject the interval, or stub "
                "the dependency."
            ),
        )

    for segment_id in thin_inferences(case.source_refs):
        yield QualityProblem(
            path=f"developer[{index}].source_refs",
            test_id=case.test_id,
            kind="thin_inference_reason",
            detail=(
                f"the citation of {segment_id} is marked `inferred` but its "
                "`inference_reason` is too short to review."
            ),
            severity=Severity.WARNING,
        )


# --- the gate -------------------------------------------------------------------


def check_quality(
    suite: TestSuite,
    cited_text: Mapping[str, Iterable[str]] | None = None,
    *,
    require_completeness: bool = False,
) -> list[QualityProblem]:
    """Every decidable quality defect in `suite`, in artifact order.

    Returns an empty list for a suite this module cannot fault — which is not
    a claim that the suite is good. These checks find contradictions and
    omissions, not wrong answers; judging whether a boundary value is the
    *right* one is the reviewer's job, and the prompt's.

    Collects everything rather than stopping at the first problem, for the
    reason every other gate here does: one report a human (or one repair
    round) can act on in full.

    `cited_text` is optional and maps a case's `test_id` to the text of the
    segments it cites; see `_all_problems`. None of the blocking checks use it,
    so the verdict here is unchanged whether it is supplied or not.
    """
    return [
        p
        for p in _all_problems(suite, cited_text, require_completeness=require_completeness)
        if p.severity is Severity.ERROR
    ]


def _duplicate_problems(suite: TestSuite) -> Iterator[QualityProblem]:
    """Section 12, at the one point where it is provable from the artifact.

    A pair of cases with the same steps, the same inputs, the same place and
    the same outcomes, and nothing to tell them apart, is one test written
    twice - no judgement involved, so it blocks. `app.testgen.analysis` does
    the comparing; this decides what a finding means for the gate.

    A pair that merely *resembles* another is a warning. Section 12 is
    explicit that two cases may be validly distinct while sharing their steps,
    so refusing them would reject correct work, and merging them is a
    judgement that can weaken failure diagnosis. The suite keeps both and a
    reviewer decides.
    """
    report = duplicate_report(suite)
    for candidate in report.duplicates:
        yield QualityProblem(
            path=f"qa[{candidate.right}]",
            test_id=candidate.right,
            kind="duplicate_case",
            detail=(
                f"this case and {candidate.left} are the same test: "
                f"{candidate.detail}. Give one of them a different condition, "
                "or drop it - a suite that repeats itself costs a run twice "
                "and diagnoses nothing new."
            ),
        )
    for candidate in report.uncertain:
        yield QualityProblem(
            path=f"qa[{candidate.right}]",
            test_id=candidate.right,
            kind="near_duplicate_case",
            detail=(
                f"this case runs the same steps in the same place as "
                f"{candidate.left}, differing only in "
                f"{', '.join(candidate.differing)}. That may be a distinct "
                "test; if it is not, one of the two is redundant."
            ),
            severity=Severity.WARNING,
        )


def _all_problems(
    suite: TestSuite,
    cited_text: Mapping[str, Iterable[str]] | None = None,
    *,
    require_completeness: bool = False,
) -> list[QualityProblem]:
    """Every finding, both severities, in artifact order.

    `cited_text` maps a `test_id` to the text of the segments that case cites.
    It is optional because most checks are decidable from the artifact alone,
    and because a caller that does not have the segments - approval, for one -
    must still get the same verdict it got before any evidence-aware check
    existed. A check that needs evidence and is given none simply does not
    fire; it never guesses.
    """
    problems: list[QualityProblem] = []
    cited = cited_text or {}
    for index, case in enumerate(suite.qa):
        problems.extend(
            _qa_case_problems(
                case,
                index,
                cited.get(case.test_id, ()),
                require_completeness=require_completeness,
            )
        )
    # Suite-level, because a duplicate is a property of a *pair*: no single
    # case is wrong on its own.
    problems.extend(_duplicate_problems(suite))
    for index, case in enumerate(suite.developer):
        problems.extend(
            _unit_case_problems(
                case,
                index,
                cited.get(case.test_id, ()),
                require_completeness=require_completeness,
            )
        )
    return problems


def review_warnings(
    suite: TestSuite, cited_text: Mapping[str, Iterable[str]] | None = None
) -> list[QualityProblem]:
    """Findings for a human to weigh, which never block a suite.

    Separate from `check_quality` on purpose. These checks are useful and
    occasionally wrong, so blocking on them would teach people to work around
    the gate; returning them alongside the verdict lets a reviewer act on a
    real signal without the validator claiming to have proved anything.

    Pass `cited_text` - a `test_id` to the text of the segments that case cites
    - to include the findings that need the evidence, `lost_exact_text` among
    them. Without it they cannot fire.
    """
    return [p for p in _all_problems(suite, cited_text) if p.severity is Severity.WARNING]


def problem_lines(problems: Iterable[QualityProblem]) -> list[str]:
    """Prompt-ready lines, each naming the case it belongs to."""
    return [problem.line() for problem in problems]


def behaviour_coverage_warnings(suite: TestSuite, flow: Flow) -> list[QualityProblem]:
    """Declared constraints the suite confirms but never probes (section 6).

    The one check here that needs the approved flow, which is why it is not
    part of `_all_problems`: every existing caller of `check_quality` and
    `review_warnings` gets exactly the verdict it got before this existed, and
    a caller that has no flow - approval, export - is not made to invent one.

    **Why this is a warning and not a gate.** The finding is that a validation
    or a rule has no case trying to break it. That is a real and measurable
    omission - `app.testgen.analysis.behaviour_coverage` proves it from the
    flow's own inventory, not from prose - but whether the missing case is
    worth writing is a coverage judgement, and section 6 says a finding a
    human must weigh is a valid outcome. Blocking would also reject suites for
    flows where the probe genuinely belongs elsewhere. It is reported with the
    categories that would close it, so a reviewer or a repair round can act on
    it without being told what the answer is.

    Nothing is invented to satisfy it: a flow declaring no constraints yields
    no findings.
    """
    report = behaviour_coverage(suite, flow)
    problems: list[QualityProblem] = []
    for behaviour in report.unprobed:
        wanted = ", ".join(behaviour.wanted_categories)
        where = (
            f" on screen {behaviour.screen_id}"
            if behaviour.screen_id is not None
            else " at flow level"
        )
        cites = (
            f" It cites {', '.join(behaviour.segment_ids)}."
            if behaviour.segment_ids
            else " It cites no segment, so a case on that screen would count."
        )
        problems.append(
            QualityProblem(
                path=behaviour.path,
                # No case owns this finding - it is about a case that is
                # absent - so the field names the behaviour instead.
                test_id=behaviour.behaviour_id,
                kind="unprobed_behaviour",
                detail=(
                    f"the approved flow declares {behaviour.description!r}"
                    f"{where}, and no case tries to violate it: every case "
                    f"citing it only confirms the behaviour. A constraint "
                    f"exists to refuse something, so write a {wanted} case "
                    f"for it, or record why it needs none.{cites}"
                ),
                severity=Severity.WARNING,
            )
        )
    return problems
