"""Whether a generated case is *meaningful*, not merely well-formed (section 3).

Pure predicates over one case. `app.testgen.quality` decides what each finding
means for the gate, exactly as it does for `app.testgen.analysis`; nothing here
knows about severities, repair or persistence.

**The gap this closes, measured.** A real generation against a three-screen
flow returned fifteen QA cases that passed every gate, and of the canonical
schema's twenty-six fields it populated eleven. Thirteen were null on *all
fifteen* cases: `objective`, `requirement_reference`, `application_area`,
`test_level`, `assertions`, `risk`, `evidence_required`, `cleanup`,
`automation`, `tags`, `notes`, `preconditions`, case-level `test_data`.

The prompt was not the gap, and this is the part worth recording. It already
instructs on every one of those fields in detail - `risk` "needs all three of
impact, likelihood and a rationale", `objective` "says what behaviour or risk
the case verifies", `application_area` "is the functionality under test". The
model was told and returned null anyway, so a longer instruction is not the
remedy: what was missing is a check that notices.

**Not every absent field is a defect**, and treating them alike would be the
opposite error. Four of those thirteen are *correctly* empty: the prompt tells
the model that `evidence_required`, `cleanup`, `tags` and `notes` "stay empty
unless the source gives them", that a precondition belongs there only when the
case cannot run without one, and that case-level `test_data` is for where the
input matters - the steps carried their own data. Requiring them would invite
exactly the fabrication section 3 forbids: a field filled to satisfy a
validator says nothing true.

So the line drawn here is **not** "the guardrail lists it":

* does its absence make the case **unverifiable or dishonest**? That is a
  defect, and `quality.py` raises it as one.
* does its absence merely leave the case **thinner than it should be**? That is
  a finding for a human, because the case still runs.
* is the field one the source may genuinely not supply? Then absence is correct
  and nothing fires.

**What was tried and removed.** Two plausible checks did not survive being
tested. One flagged a case whose citations are *all* `inferred` as presenting a
derived condition as a confirmed requirement - but citing an inferred flow rule
is the correct thing to do when the rule itself was inferred, the ref already
records `confidence` and `inference_reason`, and so the finding fired on honest
work while adding nothing a reader could not already see. The other decided
that a title was too thin to stand without `objective`, by word count, which is
not a judgement a number makes. Section 4's real need - a case saying *which*
of explicit, derived, exploratory or unresolved its expectation is - is a
contract gap, proposed below, not something to infer from citations.

**One gap this module cannot close, and does not pretend to.** `UnitTestCase`
makes `component`, `function_under_test` and `framework` *required*, and no
ingestion modality can evidence any of them - so the contract obliges a
developer case to name a symbol and a test framework that nothing could have
established. That is not a model defect to detect; it is the schema asking for
an invention. Making those three optional and adding a groundedness marker is
the smallest compatible change, and it is proposed rather than taken here
because it alters a stored artifact's contract. What is checkable today is
narrower and is checked: an asserted output value that appears in no cited
segment, and a `file_path_hint`, which is optional and therefore a choice.
"""

import re
from collections.abc import Iterable, Iterator

from app.schemas.enums import (
    BehaviorSupport,
    Grounding,
    Priority,
    QATestCategory,
    SourceConfidence,
)
from app.schemas.testing import QATestCase, UnitTestCase

#: A case in one of these is *about* an unknown, so it cannot be held to a
#: stateable assertion or a named requirement - that is the whole point of the
#: category. Section 4's exploratory class, as the schema can express it.
UNRESOLVED_CATEGORIES = frozenset({QATestCategory.EXPLORATORY})

#: The two `behavior_support` values that say the outcome is not settled. A case
#: in either is exempt from needing an assertion for the same reason an
#: `exploratory` category is: there is nothing yet to assert. This is the more
#: precise statement of it - `category` says what kind of testing is being done,
#: while `behavior_support` says how firmly the expectation is held, and a
#: `negative` case may perfectly well be the one nobody has an answer for.
UNSETTLED_SUPPORT = frozenset({BehaviorSupport.EXPLORATORY, BehaviorSupport.CLARIFICATION_REQUIRED})

#: Claiming one of these says the case matters more than the rest; section 3
#: pairs priority with risk, so this is where a rationale is owed.
HIGH_PRIORITIES = frozenset({Priority.CRITICAL, Priority.HIGH})


def is_unresolved(case: QATestCase) -> bool:
    """Whether the case is *about* an unknown rather than asserting a fact.

    Either the category says so, or `behavior_support` does. The second is the
    better signal now that it exists, and the first is kept because every suite
    stored before `behavior_support` existed carries only the category.
    """
    if case.behavior_support in UNSETTLED_SUPPORT:
        return True
    return case.category in UNRESOLVED_CATEGORIES or any(
        category in UNRESOLVED_CATEGORIES for category in case.test_type
    )


def unsupported_explicit_claim(case: QATestCase) -> bool:
    """A case calling its outcome `explicit` while citing nothing explicit.

    The one `behavior_support` value that is checkable rather than declarative:
    `explicit` says *the source states this*, and a case whose every citation
    is held `inferred` is claiming more than its own evidence carries. The
    honest value there is `derived`.

    A case citing nothing at all is not this defect - the traceability contract
    already refuses an unsourced AI case, and two findings for one fault would
    only crowd the report.
    """
    if case.behavior_support is not BehaviorSupport.EXPLICIT:
        return False
    refs = list(case.source_refs)
    if not refs:
        return False
    return all(ref.confidence is SourceConfidence.INFERRED for ref in refs)


def claims_inspection(case: UnitTestCase) -> bool:
    """Whether a developer case says it read the implementation.

    Nothing this project ingests is source code, so generation can never
    truthfully say `inspected`. A human editing a suite after reading the code
    legitimately can, which is why this is a predicate rather than a verdict:
    `app.testgen.quality` raises it for generated output and leaves an edited
    suite alone.
    """
    return case.grounding is Grounding.INSPECTED


def missing_assertions(case: QATestCase) -> bool:
    """A case with no stateable check of its own outcome.

    `expected_result` is prose for a human to read; `assertions` is what says
    how the outcome is *verified*. Without one the case has no objectively
    verifiable outcome, which is section 6's failure pattern and the reason
    this is the one completeness defect that blocks.

    Exempt for an unresolved case, which does not yet know its outcome.
    """
    return not case.assertions and not is_unresolved(case)


#: Why each thin field matters, stated once. Kept out of `thin_fields` so the
#: conditions there read as the rules they are.
_WHY_APPLICATION_AREA = (
    "nothing says which area of the application this case belongs to, so the "
    "suite cannot be read or filtered by functionality"
)
_WHY_TEST_LEVEL = (
    "nothing says what the case exercises - UI, API, integration, system - "
    "which is what decides who runs it and where"
)
_WHY_OBJECTIVE = (
    "nothing says what this case is for: `objective` is empty, so the only "
    "statement of intent is the title"
)
_WHY_OBJECTIVE_ECHO = (
    "`objective` repeats the title word for word, so it adds no statement of "
    "what the case verifies - say what behaviour or risk it establishes"
)
_WHY_RISK = (
    "the case claims {priority!r} priority and gives no `risk`, so nothing "
    "says what impact or likelihood makes it urgent"
)


#: The priority an unsubstantiated urgent case is lowered to. `MEDIUM` rather
#: than `LOW` on purpose: the case may well matter, and nothing about a missing
#: rationale says it does not - only that the urgency was not established.
DOWNGRADE_TO = Priority.MEDIUM


def claims_unsubstantiated_urgency(case: QATestCase) -> bool:
    """Whether the case claims `critical`/`high` with no risk assessment.

    The precondition for the deterministic downgrade. Deliberately narrow: it
    asks only whether the *object* is absent, because `RiskAssessment` already
    requires all three of impact, likelihood and rationale, so a present one
    cannot be half-filled. Whether a present rationale is *well* grounded is a
    judgement, and this makes none.
    """
    return case.risk is None and case.priority in HIGH_PRIORITIES


def downgraded(case: QATestCase) -> QATestCase:
    """The same case at `DOWNGRADE_TO`, with everything else untouched.

    Rebuilt through `model_validate` rather than `model_copy` so the result is
    revalidated in full - `ContractModel` sets `revalidate_instances="always"`
    for field constraints, and a priority is the only thing that changes here.
    Nothing is invented: no risk object is written, no rationale is composed,
    and the case keeps its id, its citations, its steps and its assertions.
    """
    return type(case).model_validate(
        {**case.model_dump(mode="json"), "priority": DOWNGRADE_TO.value}
    )


def thin_fields(case: QATestCase) -> Iterator[tuple[str, str]]:
    """Fields whose absence leaves the case thinner than it should be.

    Each yields `(field, why)`. None of these stops the case running, so none
    of them blocks: they are what a reviewer should see, in the vocabulary the
    guardrail uses.

    **`objective` is here, but on presence rather than on prose.** An earlier
    version decided it by a title word count, which is not a judgement a number
    makes: it fired on `"A case"` and on short-but-clear titles alike. That was
    removed. What replaced it is the same rule the other two follow - the field
    must be *there* - after a real run returned fifteen cases with `objective`
    null on every one while populating `application_area` and `test_level`,
    which had just become blocking. The pattern is consistent: a field nothing
    enforces is a field left empty.

    The one judgement kept is cheap and decidable: an `objective` that repeats
    the title verbatim states nothing the title did not, so it is reported the
    same way an absent one is. Anything subtler about the prose is a reviewer's
    call, and the fields that pin an outcome - `expected_result`, `assertions`
    - are checked on their own terms.
    """
    if case.objective is None:
        yield ("objective", _WHY_OBJECTIVE)
    elif case.objective.strip().casefold() == case.title.strip().casefold():
        yield ("objective", _WHY_OBJECTIVE_ECHO)
    if case.application_area is None:
        yield ("application_area", _WHY_APPLICATION_AREA)
    if case.test_level is None:
        yield ("test_level", _WHY_TEST_LEVEL)
    if case.risk is None and case.priority in HIGH_PRIORITIES:
        yield ("risk", _WHY_RISK.format(priority=case.priority.value))


#: A quoted string inside an assertion: the exact value it claims the code
#: returns. Same shape `quality.py` uses on a QA outcome, kept local so this
#: module stays a leaf and `quality.py` can import it.
_QUOTED = re.compile(r"[\"'‘“]([^\"'’”]{2,200})[\"'’”]")

#: Punctuation to ignore when matching a literal against the source text, so a
#: trailing full stop or a wrapping bracket is not what decides the finding.
_TRIM = " \t\r\n.,;:!?()[]{}<>\"'`*"


def invented_literal_expectations(case: UnitTestCase, cited_text: Iterable[str] = ()) -> list[str]:
    """Exact output values a unit case claims, which its evidence never states.

    **Why a unit case needs this and why it is decidable.** A `source_type` is
    one of the ingestion modalities - pdf, docx, xlsx, csv, text, markdown,
    html, transcript, audio, video. None of them is source code, so nothing in
    this system can establish what a function returns. But the honest and the
    invented forms are not distinguishable by *whether* a literal is asserted:
    a validator legitimately returns a message the source quotes verbatim, and
    asserting that message is grounded. What separates them is whether the
    literal appears in the evidence the case itself cites.

    So this reports the literals that do not. One real run asserted
    `calculateDisplayedPrice(360, true)` equals `'$360 *includes tax'` against
    a flow reconstructed from a web walkthrough - a value no cited segment
    contained, and section 4's "exact return values that have not been
    inspected" exactly.

    Given no `cited_text` it reports nothing rather than guessing, the same
    contract every other evidence-aware check here keeps.
    """
    haystack = " ".join(cited_text).casefold()
    if not haystack.strip():
        return []

    invented: list[str] = []
    for assertion in case.assertions:
        for literal in _QUOTED.findall(assertion):
            trimmed = literal.strip(_TRIM)
            # Short or purely structural literals are not claims about output:
            # a key name, a flag, an empty string. Three characters is the
            # shortest thing worth reporting as an invented value.
            if len(trimmed) < 3 or not any(ch.isalnum() for ch in trimmed):
                continue
            if trimmed.casefold() not in haystack:
                invented.append(trimmed)
    return invented


def claims_a_source_path(case: UnitTestCase) -> bool:
    """Whether the case names a file it cannot have looked at.

    `file_path_hint` is optional, so setting it is a choice, and no ingestion
    modality can evidence a repository path. `component`,
    `function_under_test` and `framework` are *required* by the schema, so
    naming them is not a choice the model made and is not reported here - see
    this module's docstring and the proposed contract change.
    """
    return case.file_path_hint is not None
