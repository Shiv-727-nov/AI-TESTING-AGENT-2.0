"""What the source says a tester may rely on, extracted from the source itself.

**The gap this fills.** `app.testgen.quality` already refuses a case that
depends on a state it cannot produce: rule `unreproducible_precondition`
demands the fixture, seed, configuration, simulation or mock that establishes
it, and `app.testgen.prompt` rules 20-26 already tell the model to name one.
Both work. What nothing supplies is the *answer* — which mechanisms this
project actually has.

So the model is asked to name a mechanism while also being told (rule 21) to
"claim no fixture, API or admin screen that the source does not mention". Caught
between those, it writes the bare state: "Account is in a locked state". The
gate then correctly refuses it, and a 69-case CampusOne suite was rejected over
ten such cases on 2026-10-24.

The answer is usually in the document. The CampusOne specification has an
"Environment assumptions" section stating the UAT environment has pre-seeded
fictional users, an "Entry criteria" section stating test accounts are seeded,
and a "Test data conventions" section giving the identifier shapes to use. None
of that was reaching the point where a precondition is written.

**This module reads only the project's own segments.** Every entry it returns
carries the `segment_id` that establishes it, so a repair built on a contract
is as traceable as the generation was, and a project whose source says nothing
about its environment gets an empty contract rather than an invented one. It
asserts nothing, adds no vocabulary of its own about any particular system, and
calls no provider.

**It is deliberately not a relaxation of the gate.** A documented contract is an
input to *repair* - it says what a precondition may truthfully name - never a
reason to accept a precondition that names nothing. `app.testgen.quality` keeps
exactly the verdicts it had.

Pure: no database, no provider, no network.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "EnvironmentContract",
    "EnvironmentFact",
    "extract_environment_contract",
]


class _Segment(Protocol):
    """The two attributes this module reads, from an ORM row or a contract."""

    segment_id: str
    text: str


#: How much of a segment's sentence is quoted into a fact. Long enough to carry
#: the mechanism, short enough that a repaired precondition stays readable.
_MAX_QUOTE_CHARS = 220

#: At least one Latin letter. The classifiers below are an English vocabulary,
#: and this pipeline positively expects Hinglish, Tamil and Devanagari source
#: material — so a sentence they cannot read gets **no label**, not a guessed
#: one. The same choice `quality._is_readable` makes, for the same reason: a
#: confident wrong classification is worse than an admitted unknown.
_LATIN_LETTER = re.compile(r"[A-Za-z]")

#: A sentence or bullet boundary. Specifications in this project arrive as
#: flattened PDF text, so a bullet is as likely a boundary as a full stop.
_SENTENCE = re.compile(r"(?<=[.;])\s+|\s*[•·]\s*|\s*\n\s*")

#: States the environment provides *already* — nothing has to produce them.
#: This is the weakest and most common kind of contract: "the UAT environment
#: has pre-seeded fictional users" means a test may assume a user exists.
_PROVISIONED = re.compile(
    r"\b(?:pre-?seeded|seeded|pre-?configured|pre-?populated|provisioned|"
    r"available|configured)\b",
    re.IGNORECASE,
)

#: Says the sentence is about the test environment rather than the product.
#: Required along`_PROVISIONED`, because "configured" alone appears throughout
#: a functional specification and would make almost every sentence a fact.
_ENVIRONMENT_SUBJECT = re.compile(
    r"\b(?:uat|test|testing|staging|sandbox|qa)\s+"
    r"(?:environment|environments|system|instance|accounts?|data|users?|"
    r"fixture|fixtures)\b"
    r"|\benvironment\s+assumptions?\b"
    r"|\bentry\s+criteria\b"
    r"|\btest\s+data\s+conventions?\b"
    r"|\btest\s+(?:accounts?|users?|credentials?|data)\b",
    re.IGNORECASE,
)

#: A mechanism the source itself offers for *producing* a state: a simulation,
#: a mock, an admin route. Distinct from `_PROVISIONED`, which is about what
#: already exists.
_SIMULATION = re.compile(
    r"\b(?:simulated|simulate|simulation|mocked|mock|stubbed|stub|"
    r"intercepted|interception|injected|fault\s+injection|"
    r"test\s+double|admin\s+(?:screen|route|api|endpoint)|"
    r"test\s+api|back\s?office)\b",
    re.IGNORECASE,
)

#: An identifier convention: "Use student IDs such as STU-20481 and course
#: codes such as CSE210". The examples are what a repaired step can cite as the
#: shape of a value, and they are fabricated by the document's own statement.
_CONVENTION = re.compile(r"\b(?:use|uses|such\s+as|for\s+example|e\.g\.)\b", re.IGNORECASE)

#: A token that looks like a document-supplied identifier: STU-20481, CSE210,
#: 2026-FALL, ORD-1. Upper-case with a digit, which is what distinguishes an
#: identifier from an ordinary capitalised word.
_IDENTIFIER_TOKEN = re.compile(r"\b(?=[A-Z0-9][A-Z0-9-]{2,})(?=[^\s]*\d)[A-Z0-9][A-Z0-9-]{2,}\b")

#: A sentence that *repeats* an action enough times to change something:
#: "five consecutive failed sign-in attempts". The count has to sit next to a
#: repetition noun, or the sentence has to say "consecutive"/"successive"/
#: "repeated" outright.
#:
#: **Adjacency is the whole point.** A looser version — any "after" plus any
#: digit anywhere — read a *page number* as a threshold: "Page 6 4.1
#: Cross-workflow continuity After a successful registration..." matched on the
#: 6 and the 4, and a continuity requirement was offered to the model as a state
#: a test could produce by acting.
_REPETITION = re.compile(
    r"\b(?:consecutive|successive|repeated|repeatedly)\b"
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d{1,3})\s+"
    r"(?:(?:consecutive|successive|repeated|failed|invalid|unsuccessful|wrong)\s+)*"
    r"(?:attempts?|tries|retries|sign-?ins?|log-?ins?|failures?|times|submissions?)\b",
    re.IGNORECASE,
)

#: A duration a test can reach by controlling the clock rather than waiting —
#: prompt rule 25's "move the clock; never wait". Also a producible state, by a
#: different mechanism.
_DURATION = re.compile(r"\b\d{1,4}\s*(?:second|minute|hour|day|week)s?\b", re.IGNORECASE)

#: The consequence that makes a repetition or a duration worth driving *to*: a
#: state the system enters and a case can then test.
#:
#: Required alongside `_REPETITION` or `_DURATION`, because a count on its own
#: is not a state. "The description must contain 10-2,000 characters after
#: trimming whitespace" has a count and no state change: it is a field
#: validation, and offering it as a producible state was wrong.
_STATE_CONSEQUENCE = re.compile(
    r"\b(?:lock(?:s|ed|out)?|suspend(?:s|ed)?|disabl(?:e|es|ed)|"
    r"block(?:s|ed)?|ban(?:s|ned)?|"
    r"expir(?:e|es|ed|y|ation)|invalidat(?:e|es|ed)|revok(?:e|es|ed)|"
    r"deactivat(?:e|es|ed)|cancel(?:s|led|ed)?|clos(?:e|es|ed)|"
    r"freez(?:e|es)|frozen|reset(?:s)?)\b",
    re.IGNORECASE,
)

#: A sentence that is a rule about *behaviour* rather than about setup: a
#: calculation, a field constraint, a cross-workflow expectation. Recognised so
#: it can be classified as `business_rule` and kept **out** of the groups that
#: license a setup mechanism - it is already in the evidence catalogue, and
#: repeating it under "states a case can produce" is what misled the model.
_BUSINESS_RULE = re.compile(
    r"\b(?:must\s+(?:contain|show|display|not|match|be)|calculated|calculation|"
    r"divided\s+by|percentage|rounded|decimal\s+place|"
    r"continuity|cross-?workflow|inline|"
    r"character(?:s)?\s+after|between\s+\d+\s+and\s+\d+)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvironmentFact:
    """One thing the source says about the test environment, with its citation.

    `quote` is the source's own words, clipped. Nothing is paraphrased: a
    repaired precondition quotes the document rather than this module's reading
    of it, so a reviewer can check the claim against the segment.
    """

    kind: str
    quote: str
    segment_id: str

    def cite(self) -> str:
        """The quote with its segment id, for a repaired artifact to carry."""
        return f"{self.quote} ({self.segment_id})"


@dataclass(frozen=True)
class EnvironmentContract:
    """Everything the source establishes about how tests may be set up.

    Five kinds, kept apart because they license different repairs:

    * `provisioned` — states that already exist. Licenses "the seeded test
      account", nothing more.
    * `simulations` — mechanisms for producing a state the environment does not
      already hold.
    * `thresholds` — rules a test can *drive* a state to by acting, which is the
      strongest kind: a lockout reachable by five failed sign-ins needs no
      fixture at all.
    * `conventions` — identifier shapes the document supplies.
    * `identifiers` — the literal example identifiers it names.

    An empty contract is the normal result for a source that says nothing about
    its environment, and it licenses no repair whatsoever.
    """

    provisioned: tuple[EnvironmentFact, ...] = ()
    simulations: tuple[EnvironmentFact, ...] = ()
    thresholds: tuple[EnvironmentFact, ...] = ()
    conventions: tuple[EnvironmentFact, ...] = ()
    #: Rules about *behaviour* - calculations, field constraints, cross-workflow
    #: expectations. Recorded so the classification is auditable, and
    #: deliberately **not** offered as a setup mechanism: they are already in
    #: the evidence catalogue, and repeating them under "states a case can
    #: produce by acting" is what misled the model.
    business_rules: tuple[EnvironmentFact, ...] = ()
    #: Sentences that look environmental and could not be placed. Reported for
    #: a human read rather than guessed at, the same choice
    #: `SegmentRole.UNCLASSIFIED` makes - a confident wrong label is worse than
    #: an admitted unknown.
    needs_review: tuple[EnvironmentFact, ...] = ()
    identifiers: tuple[str, ...] = ()
    #: Every fact, in discovery order, for reporting.
    facts: tuple[EnvironmentFact, ...] = field(default=())

    @property
    def is_empty(self) -> bool:
        return not self.facts

    @property
    def licenses_anything(self) -> bool:
        """Whether any fact actually permits a setup mechanism or a value.

        `business_rule` and `needs_review` facts are recorded for audit and
        license nothing, so a contract holding only those has nothing to tell a
        model. Rendering a section for it would print an "everything is
        unknown" notice derived from rules that were never about setup - which
        reads as a stronger claim than the evidence supports.
        """
        return bool(self.provisioned or self.simulations or self.thresholds or self.conventions)

    def to_metrics(self) -> dict[str, Any]:
        """Flat and JSON-safe, for a run record or a diagnostic."""
        return {
            "provisioned": len(self.provisioned),
            "simulations": len(self.simulations),
            "thresholds": len(self.thresholds),
            "conventions": len(self.conventions),
            "business_rules": len(self.business_rules),
            "needs_review": len(self.needs_review),
            "identifiers": list(self.identifiers[:12]),
            "cited_segments": sorted({fact.segment_id for fact in self.facts}),
        }

    def threshold_for(self, state: str) -> EnvironmentFact | None:
        """A rule whose own words reach the state `state` describes.

        Matched on the *state's* content words appearing in the rule, so a
        "locked account" precondition finds "the account is locked for 15
        minutes" and a "cancelled session" one does not. Conservative: a state
        whose vocabulary appears in no rule gets `None`, and the caller must
        then leave the case alone.
        """
        return self._best_match(self.thresholds, state)

    def simulation_for(self, state: str) -> EnvironmentFact | None:
        """A mechanism the source offers for producing `state`."""
        return self._best_match(self.simulations, state)

    def provisioning_for(self, state: str) -> EnvironmentFact | None:
        """A statement that `state`'s subject already exists in the environment."""
        return self._best_match(self.provisioned, state)

    @staticmethod
    def _best_match(facts: Sequence[EnvironmentFact], state: str) -> EnvironmentFact | None:
        """The fact covering **every** content word of `state`, or `None`.

        Full coverage, not best overlap. An earlier draft took the highest
        overlap and produced two confident, wrong answers on real CampusOne
        text: "cancelled session" matched a rule about session behaviour after
        logout because both say "session", and "network failure during upload"
        matched BR-03 because both say "fail". A repair built on either would
        have cited a rule about something else and read as grounded.

        Requiring every word means the failure mode is a missing repair, which
        a residual problem reports honestly, rather than a wrong one. Where
        several facts qualify, the longest quote wins: it is the most specific
        statement, and ties break on `segment_id` so the result is stable.
        """
        wanted = _content_words(state)
        if not wanted:
            return None
        covering = [fact for fact in facts if wanted <= _content_words(fact.quote)]
        if not covering:
            return None
        return max(covering, key=lambda fact: (len(fact.quote), fact.segment_id))


#: Words too common to carry meaning when matching a state to a rule.
_STOPWORDS = frozenset(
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
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "without",
        "must",
        "should",
        "may",
        "can",
        "account",
        "state",
        "states",
        "user",
        "users",
        "test",
        "tests",
        "case",
        "cases",
        "during",
        "after",
        "before",
        "while",
        "when",
        "where",
        "which",
        "who",
        "whose",
        "what",
        "there",
        "their",
        "then",
        "than",
        "them",
        "they",
        "some",
        "any",
        "each",
    ]
)


#: State vocabulary folded to one stem, so a precondition and the rule that
#: produces it match even when they inflect differently. "Account lockout" and
#: "the account is locked" are the same state, and the CampusOne suite wrote the
#: first while BR-03 states the second.
#:
#: **Only words that name the same state belong here.** This map can create a
#: match, so a wrong entry would let a repair cite a rule about something else.
#: Each pair is a morphological variant of one word, never two words that merely
#: occur together - `cancel`/`cancelled` yes, `cancel`/`refund` never.
_STATE_STEMS: dict[str, str] = {
    "lockout": "lock",
    "lockouts": "lock",
    "locked": "lock",
    "locking": "lock",
    "locks": "lock",
    "cancelled": "cancel",
    "canceled": "cancel",
    "cancellation": "cancel",
    "cancellations": "cancel",
    "cancels": "cancel",
    "suspended": "suspend",
    "suspension": "suspend",
    "expired": "expire",
    "expiry": "expire",
    "expiration": "expire",
    "rejected": "reject",
    "rejection": "reject",
    "failed": "fail",
    "failure": "fail",
    "failures": "fail",
    "failing": "fail",
    "submitted": "submit",
    "submission": "submit",
    "approved": "approve",
    "approval": "approve",
    "archived": "archive",
    "disabled": "disable",
    "deactivated": "deactivate",
    "blocked": "block",
}


def _content_words(text: str) -> set[str]:
    """Lower-cased words that carry meaning, folded to a common state stem.

    Crude on purpose: this decides whether a rule is *about* a state, and a real
    stemmer would be a dependency and a new failure mode for a function whose
    wrong answer must be "no match" rather than a wrong match. Beyond the
    explicit `_STATE_STEMS` map only a plural `s` is stripped.
    """
    words = set()
    for raw in re.findall(r"[A-Za-z]{3,}", text.lower()):
        if raw in _STOPWORDS:
            continue
        folded = _STATE_STEMS.get(raw)
        if folded is None:
            folded = raw[:-1] if raw.endswith("s") and len(raw) > 4 else raw
        words.add(folded)
    return words


def _clip(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= _MAX_QUOTE_CHARS:
        return collapsed
    return f"{collapsed[:_MAX_QUOTE_CHARS].rstrip()}…"


def _sentences(text: str) -> Iterable[str]:
    for piece in _SENTENCE.split(text):
        stripped = piece.strip()
        if len(stripped) >= 12:
            yield stripped


def extract_environment_contract(
    segments: Sequence[_Segment],
) -> EnvironmentContract:
    """Read the test-environment contract out of a project's own segments.

    Deterministic and order-stable: the same segments always produce the same
    contract, because a repair built on it would otherwise vary between runs of
    the same suite.

    Each sentence is classified at most once, strongest kind first — a
    threshold rule that also mentions a simulation is a threshold, because
    driving a state by acting needs no fixture at all and is the better repair.
    A sentence matching nothing is skipped, which is what keeps a functional
    specification's ordinary prose out of the contract.
    """
    provisioned: list[EnvironmentFact] = []
    simulations: list[EnvironmentFact] = []
    thresholds: list[EnvironmentFact] = []
    conventions: list[EnvironmentFact] = []
    business_rules: list[EnvironmentFact] = []
    needs_review: list[EnvironmentFact] = []
    identifiers: list[str] = []
    facts: list[EnvironmentFact] = []

    for segment in segments:
        text = getattr(segment, "text", "") or ""
        segment_id = getattr(segment, "segment_id", "") or ""
        if not text or not segment_id:
            continue
        for sentence in _sentences(text):
            quote = _clip(sentence)
            if not _LATIN_LETTER.search(sentence):
                continue

            # A rule about behaviour is settled first, so a calculation or a
            # field constraint can never fall through into `threshold`. It is
            # recorded rather than dropped - the classification is auditable,
            # and `render_environment` keeps this kind out of the groups that
            # license a mechanism.
            if _BUSINESS_RULE.search(sentence) and not _REPETITION.search(sentence):
                fact = EnvironmentFact("business_rule", quote, segment_id)
                business_rules.append(fact)
                facts.append(fact)
                continue

            # A state a case can *drive* to: repeat an action enough times, or
            # advance the clock far enough, and the system enters it. Both
            # halves are required - a count with no consequence is a field
            # validation, and a consequence with no count is an ordinary rule.
            reachable = _REPETITION.search(sentence) or _DURATION.search(sentence)
            if reachable and _STATE_CONSEQUENCE.search(sentence):
                fact = EnvironmentFact("threshold", quote, segment_id)
                thresholds.append(fact)
                facts.append(fact)
                continue

            # The environment subject is required for both of the next two: it
            # is what separates "the UAT environment is configured" from the
            # thousands of product sentences that use the same verbs.
            environmental = bool(_ENVIRONMENT_SUBJECT.search(sentence))

            if _SIMULATION.search(sentence) and environmental:
                fact = EnvironmentFact("simulation", quote, segment_id)
                simulations.append(fact)
                facts.append(fact)
                continue

            if _PROVISIONED.search(sentence) and environmental:
                fact = EnvironmentFact("provisioned", quote, segment_id)
                provisioned.append(fact)
                facts.append(fact)
                continue

            if _CONVENTION.search(sentence) and environmental:
                found = _IDENTIFIER_TOKEN.findall(sentence)
                if found:
                    fact = EnvironmentFact("convention", quote, segment_id)
                    conventions.append(fact)
                    facts.append(fact)
                    identifiers.extend(found)
                    continue

    return EnvironmentContract(
        provisioned=tuple(provisioned),
        simulations=tuple(simulations),
        thresholds=tuple(thresholds),
        conventions=tuple(conventions),
        business_rules=tuple(business_rules),
        needs_review=tuple(needs_review),
        identifiers=tuple(dict.fromkeys(identifiers)),
        facts=tuple(facts),
    )
