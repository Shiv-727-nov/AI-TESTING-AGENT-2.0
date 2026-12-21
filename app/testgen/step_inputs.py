"""Whether a step's input is actually defined somewhere a tester can find it.

**The defect this replaces.** `app.testgen.quality._case_supplies_a_value_elsewhere`
answered that question like this:

    if case.preconditions:
        return True
    return any(step.test_data for step in case.steps)

Its docstring says "a precondition **naming the data**". The code only checked
that the list was non-empty, so *any* precondition suppressed
`missing_test_data` for every step of that case — including a precondition
about something else entirely. A case whose only precondition was "Account is
in a locked state" had the input check switched off for all of its steps.

That is not a theoretical hole. It is why six of the ten CampusOne problems on
2026-10-24 could be made to disappear by writing a precondition, and why a
repair that wrote one had to carry them forward as *masked* rather than fixed.

**What this module decides instead**, per step rather than per case:

1. the step carries its own `test_data` — the normal, unambiguous answer;
2. the case carries `test_data` of its own, which the prompt defines as "the
   case's data as a whole";
3. a **precondition that defines a value** and is **about this step's input**;
4. another step's `test_data`, which stays accepted for the reason the original
   docstring gives: the contract asks that the value exist somewhere a reader
   can find it, not that every step repeat it.

Clause 3 is the fix. A precondition only suppresses the check when it both
carries something value-shaped — a quoted literal, an identifier, an address, a
number, a `key: value` pair — and shares vocabulary with what the step types.
"Account is in a locked state" satisfies neither and no longer silences
anything.

**Conservative in the direction that matters.** A validator that wrongly
reports a problem teaches a generator to stop writing good cases, so every rule
here answers "is the input defined?" with *yes* on any honest signal, and the
relatedness test is a single shared content word rather than a strict match. It
reads only Latin-script words, for the reason `quality._is_readable` gives: a
Hinglish or Tamil step must not be judged through an English vocabulary.

Pure: no database, no provider, no network.
"""

from __future__ import annotations

import re
from typing import Protocol

__all__ = [
    "precondition_defines_a_value",
    "step_input_is_defined",
]


class _Step(Protocol):
    action: str
    test_data: str | None


class _Case(Protocol):
    preconditions: list[str]
    test_data: object
    steps: list


#: A literal in quotes: 'STU-20481', "wrong-pass". The clearest way a
#: precondition states a value, and the shape the prompt's rule 20 asks for.
_QUOTED = re.compile(r"[\"'‘“][^\"'’”]{1,200}[\"'’”]")

#: An address, which is a value whatever surrounds it.
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

#: A document-supplied identifier: STU-20481, CSE210, ORD-1, 2026-FALL. Upper
#: case with a digit, which is what separates an identifier from a capitalised
#: word. The same shape `app.testgen.environment` reads out of a conventions
#: section, so a precondition citing the convention is recognised here.
_IDENTIFIER = re.compile(r"\b(?=[A-Z0-9][A-Z0-9_-]{2,})(?=[^\s]*\d)[A-Z0-9][A-Z0-9_-]{2,}\b")

#: `field: value` or `field = value`, the other way a precondition states data.
#:
#: Both halves are constrained, because a loose version read
#: "following the source rule:  ." out of a repaired precondition as though the
#: full stop were a value. The key is at most three words — a field name, not a
#: clause — and the value must begin with something a tester could type.
_KEY_VALUE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9_-]*(?:[ ][A-Za-z][A-Za-z0-9_-]*){0,2}"
    r"\s*[:=]\s*"
    r"[A-Za-z0-9\"'][^\s]{0,80}"
)

#: A bare number carrying a unit or a count — "stock 0", "20 MB", "5 attempts".
#: A digit alone is not enough: "BR-03" and "section 2.1" are references, not
#: data, and `_IDENTIFIER` already covers the identifier shapes.
_QUANTITY = re.compile(
    r"\b\d+(?:\.\d+)?\s*"
    r"(?:mb|kb|gb|%|percent|chars?|characters?|items?|units?|attempts?|times?|"
    r"minutes?|seconds?|hours?|days?)\b"
    r"|\b(?:stock|quantity|qty|count|balance|amount|total|limit)\s+\d+",
    re.IGNORECASE,
)

#: A snake_case or dotted fixture name — `student_fixture`, `seed.student`.
#: Naming the fixture that holds the data is a documented reference to it, which
#: is what clause 3 asks for.
_FIXTURE_NAME = re.compile(r"\b\w+(?:_(?:fixture|factory|seed|stub|mock|double|account))\b")

#: At least one Latin letter: the gate for reading this text at all.
_LATIN_LETTER = re.compile(r"[A-Za-z]")

#: A quotation of the source, with its segment citation — the shape
#: `app.testgen.executability` writes and the shape rule 21 asks a model for.
#: Stripped before looking for values, because **a citation is evidence, not
#: test data.** A repaired precondition quoting "Security BR-03 After five
#: consecutive failed sign-in attempts..." carries an identifier-shaped token
#: (`BR-03`) that no tester can type into a field; counting it would let a
#: statement about *why* the state exists stand in for the value a step needs.
_SOURCE_QUOTATION = re.compile(r"[\"'‘“][^\"'’”]{1,400}[\"'’”]\s*\(seg_[0-9a-f]+_\d+\)")

#: A bare segment citation, stripped for the same reason.
_SEGMENT_CITATION = re.compile(r"\(?seg_[0-9a-f]+_\d+\)?")

#: Words too common to establish that a precondition is about a step's input.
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
        "but",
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
        "their",
        "then",
        "this",
        "to",
        "use",
        "used",
        "using",
        "was",
        "were",
        "what",
        "when",
        "which",
        "will",
        "with",
        "exist",
        "exists",
        "existing",
        "given",
        "already",
        "valid",
        "available",
        "case",
        "cases",
        "test",
        "tests",
        "step",
        "steps",
        "screen",
        "page",
        "system",
        "user",
        "users",
        "account",
        "accounts",
        "state",
        "states",
        "there",
    ]
)

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]{2,}")


def _content_words(text: str) -> set[str]:
    """Meaningful lower-cased words, plurals folded, stopwords dropped."""
    words: set[str] = set()
    for raw in _WORD.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        words.add(raw[:-1] if raw.endswith("s") and len(raw) > 4 else raw)
    return words


def precondition_defines_a_value(text: str) -> bool:
    """Whether `text` actually states data a tester could type.

    The question the replaced code never asked. A precondition may legitimately
    establish a *state* without establishing any *value* — "Account is in a
    locked state" is a complete, reproducible precondition once its mechanism
    is named, and it still tells nobody what to type into a password field.

    Six shapes count, every one of them something a reader could copy: a quoted
    literal, an email address, an identifier, a `key: value` pair, a quantity
    with a unit, or a named fixture that holds the data. Anything else is prose
    about the world, not data.
    """
    if not text or not _LATIN_LETTER.search(text):
        return False
    # A quotation of the source and its citation are evidence for the state,
    # never data for a field. Removed first so what remains is only what the
    # case itself supplies.
    text = _SEGMENT_CITATION.sub(" ", _SOURCE_QUOTATION.sub(" ", text))
    return any(
        pattern.search(text)
        for pattern in (
            _QUOTED,
            _EMAIL,
            _IDENTIFIER,
            _KEY_VALUE,
            _QUANTITY,
            _FIXTURE_NAME,
        )
    )


def _is_about(precondition: str, action: str) -> bool:
    """Whether `precondition` is plausibly about what `action` types.

    One shared content word is enough, deliberately. A stricter rule would
    reject correct cases - "Seed the student STU-20481" against "Enter the
    student ID" shares only `student` - and the cost of being wrong here is a
    false problem report on a case that did define its data, which is the
    expensive direction. An *unrelated* precondition shares nothing, which is
    the case this exists to catch.
    """
    if not _LATIN_LETTER.search(action):
        return False
    return bool(_content_words(precondition) & _content_words(action))


def step_input_is_defined(case: _Case, step: _Step) -> bool:
    """Whether this step's input is defined somewhere, per step.

    Replaces `quality._case_supplies_a_value_elsewhere`, which asked the same
    question about the whole case and answered yes for any non-empty
    `preconditions`. Clauses 1, 2 and 4 keep that function's leniency exactly;
    only the precondition clause is narrowed.

    Clause 4 is deliberately left wide: another step's `test_data` still
    satisfies the check for its siblings. Narrowing it is a separate judgement
    about a different sentence in the contract - "the value exists somewhere a
    reader can find it" - and tightening two rules in one change would make a
    regression impossible to attribute.
    """
    if step.test_data:
        return True
    if getattr(case, "test_data", None):
        return True
    for precondition in case.preconditions:
        if precondition_defines_a_value(precondition) and _is_about(precondition, step.action):
            return True
    return any(other.test_data for other in case.steps if other is not step)
