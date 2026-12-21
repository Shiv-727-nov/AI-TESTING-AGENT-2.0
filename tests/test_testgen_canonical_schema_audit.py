"""The canonical schema, field by field, against the required structure.

**Provenance, stated first.** This audit was built across several sessions in
which the 19-section specification could not be read - first from a list of
field *names*, then from the semantics the task text supplied for each. The
specification was finally supplied in full, as Appendix A of the
implementation brief, and `tests/test_testgen_specification_conformance.py`
holds the checks that reading it produced. What that reading changed is
recorded there and in the rows below; what it did not change is that the
sections about an agent's *behaviour* - coverage analysis, the expansion loop,
the report format - are not properties of a schema and are not asserted
anywhere.

All twenty-six fields are accounted for: twenty-five present and one - a
step's `input` - carried by `test_data` under an explicit alias, which a
second field would only duplicate. Four of the earlier verdicts were
*corrections* rather than additions: `test_type` had been read as the single
`category` (an array reduced to one value), `test_level` as suite membership
(who runs a case, not what it exercises), `application_area` as `screen_id` (a
functionality, not a location), and `test_data` as the step-level field only.
Each row below says which.

**Why a test rather than a document.** An audit in prose goes stale the first
time someone adds a field. This one is executable: every `PRESENT` and `MAPPED`
verdict is checked against the live schemas, and every absence is checked too -
so adding one of these fields makes this module fail until its row is updated.
That is not hypothetical: it is how this file came to be edited when `target`,
`assertions` and `status` arrived. The table is the deliverable; the assertions
keep it true.

**The distinction that matters.** A field being absent is not the same as
information being lost. `tags` is absent and nothing downstream asks for it.
`steps[].target` was absent *and* Phase 2 demonstrably could not recover what
it would have carried - which is why `LOSS` records the two differently, and
why `target` was the first of the three to be implemented.
"""

from dataclasses import dataclass
from enum import StrEnum

import pytest

from app.schemas.testing import (
    CaseAssertion,
    QATestCase,
    QATestStep,
    TestSuite,
    UnitTestCase,
)


class Verdict(StrEnum):
    """What the audit found for one required field.

    The four answers the task asks for: present, faithfully mapped, needing a
    compatible extension, or not yet populatable from anything this system
    holds.
    """

    #: A field of the same name and meaning exists.
    PRESENT = "present"
    #: The information is carried faithfully by an existing field or by the
    #: structure, under another name. Adding the required name would duplicate
    #: it, which the task forbids.
    MAPPED = "mapped"
    #: Absent, and the shape is unambiguous from the name: a string. Ready to
    #: add on the same terms as `target` was, and held only because nothing
    #: reads it and the specification may define more than a string.
    EXTENSION_READY = "extension_ready"
    #: Absent, and what it should contain cannot be decided without the
    #: specification - an enum, a list or an object, and which values.
    NEEDS_SPEC = "needs_spec"


class Loss(StrEnum):
    """Whether the absence costs anything today."""

    #: Phase 2 has been shown to need this and to be unable to recover it.
    DEMONSTRATED = "demonstrated"
    #: Nothing downstream asks for it yet, so nothing is lost by its absence.
    NONE_YET = "none_yet"
    #: Not applicable: the information is present or mapped.
    NOT_LOST = "not_lost"


#: The two verdicts that mean "nothing carries this yet".
_ABSENT = frozenset({Verdict.EXTENSION_READY, Verdict.NEEDS_SPEC})


@dataclass(frozen=True)
class Row:
    """One required field, where it lives, and what is missing."""

    field: str
    verdict: Verdict
    carrier: str
    loss: Loss
    note: str


#: The audit. `carrier` is a dotted path into the live schemas for PRESENT and
#: MAPPED rows, and the empty string for the two absent verdicts.
REQUIRED: tuple[Row, ...] = (
    Row(
        "test_id",
        Verdict.PRESENT,
        "QATestCase.test_id",
        Loss.NOT_LOST,
        "Unique across the suite, and stable: the suite validator rejects duplicates.",
    ),
    Row("title", Verdict.PRESENT, "QATestCase.title", Loss.NOT_LOST, "One clause."),
    Row(
        "objective",
        Verdict.PRESENT,
        "QATestCase.objective",
        Loss.NOT_LOST,
        "Optional: the behaviour or risk verified, where the one-clause title "
        "does not say it. Null rather than a restatement of the title.",
    ),
    Row(
        "requirement_reference",
        Verdict.PRESENT,
        "QATestCase.requirement_reference",
        Loss.NOT_LOST,
        "Optional, and null unless the source names one: this project traces "
        "to segments through `source_refs`, and minting an identifier the "
        "source never used would be inventing a requirement. An exploratory "
        "objective goes here on the same terms.",
    ),
    Row(
        "application_area",
        Verdict.PRESENT,
        "QATestCase.application_area",
        Loss.NOT_LOST,
        "**A corrected mapping.** It was read as `screen_id`, and the two are "
        "different questions: 'checkout totals' is an area, `cart.html` is a "
        "location. Both now exist, `screen_id` keeps its coverage and "
        "traceability duties, and the area is null when the source names no "
        "coarser grouping.",
    ),
    Row(
        "test_type",
        Verdict.PRESENT,
        "QATestCase.test_type",
        Loss.NOT_LOST,
        "**A corrected mapping.** It was read as the single `category`, which "
        "reduced an array to one value and lost the second category of every "
        "case that has one. `test_type` is now the list, `category` stays as "
        "the primary and the one every gate and export reads, and a validator "
        "keeps them consistent - the list defaults to `[category]`, which is "
        "what a one-category case means. The vocabulary is section 4's "
        "nineteen categories, not the original five: a security or "
        "accessibility case could not previously say what it was.",
    ),
    Row("priority", Verdict.PRESENT, "QATestCase.priority", Loss.NOT_LOST, "`Priority`."),
    Row(
        "risk",
        Verdict.PRESENT,
        "QATestCase.risk",
        Loss.NOT_LOST,
        "`RiskAssessment`: impact, likelihood and rationale, all free strings "
        "because the scales belong to the specification. Optional, because a "
        "rating nobody can justify from the requirements or the evidence is "
        "decoration - and priority was never the same thing.",
    ),
    Row(
        "test_level",
        Verdict.PRESENT,
        "QATestCase.test_level",
        Loss.NOT_LOST,
        "**A corrected mapping.** It was read as suite membership, and those "
        "are two questions: `qa` versus `developer` is who runs a case, the "
        "level is what it exercises - UI, API, integration, system, "
        "performance, security. Suite membership is unchanged and the level "
        "is its own optional field, which is also what lets a non-UI case say "
        "so.",
    ),
    Row(
        "preconditions",
        Verdict.PRESENT,
        "QATestCase.preconditions",
        Loss.NOT_LOST,
        "Free text, and the quality gate requires a reproducible mechanism.",
    ),
    Row(
        "test_data",
        Verdict.PRESENT,
        "QATestCase.test_data",
        Loss.NOT_LOST,
        "**A corrected mapping.** The step-level `test_data` is what a step "
        "types; the case-level `TestDataSpec` is what the case's data *is* - "
        "a description, named values, and references to secrets held outside "
        "the artifact. Both exist and neither overwrites the other. `values` "
        "holds any JSON type, which section 11 needs: a boundary of `0` is "
        'not a test of `"0"`.',
    ),
    Row(
        "steps[].step_number",
        Verdict.PRESENT,
        "QATestStep.step_number",
        Loss.NOT_LOST,
        "Serialised, and derived from the position when a case omits it. The "
        "order remains the authority: a number that disagrees with its "
        "position is refused, so the two cannot drift.",
    ),
    Row(
        "steps[].action",
        Verdict.PRESENT,
        "QATestStep.action",
        Loss.NOT_LOST,
        "Natural language. Phase 2 reads an `Operation` out of its leading verb.",
    ),
    Row(
        "steps[].target",
        Verdict.PRESENT,
        "QATestStep.target",
        Loss.NOT_LOST,
        "A string, per the authoritative decision: the control as the approved "
        "flow labels it, or a description of one the flow does not list. Never "
        "a selector - whether it can be found is decided downstream by looking "
        "for it in the evidence, which is what keeps an unvalidated target from "
        "reading as a validated one.",
    ),
    Row(
        "steps[].input",
        Verdict.MAPPED,
        "QATestStep.test_data",
        Loss.NOT_LOST,
        "The step's input, verbatim including padding (`VerbatimStr`). Named "
        "`input` by the specification and `test_data` by every artifact here, "
        "so both validate through an explicit alias and the stored name is "
        "unchanged. Phase 2 already splits `Label: value` lists into "
        "per-field entries.",
    ),
    Row(
        "expected_results",
        Verdict.PRESENT,
        "QATestCase.expected_results",
        Loss.NOT_LOST,
        "The canonical list, defaulting to `[expected_result]` - which is what "
        "a one-outcome case always meant. The singular field stays as the "
        "primary statement and the list's first entry, so an older artifact "
        "reads without translation and rule 27 still governs its grounding.",
    ),
    Row(
        "assertions[].assertion",
        Verdict.PRESENT,
        "QATestCase.assertions",
        Loss.NOT_LOST,
        "A list of `CaseAssertion`, each one checkable part of the prose "
        "outcome. Empty is legitimate: an outcome the evidence cannot "
        "establish declares no assertion rather than an invented one.",
    ),
    Row(
        "assertions[].verification_method",
        Verdict.PRESENT,
        "CaseAssertion.verification_method",
        Loss.NOT_LOST,
        "A free string, because the method vocabulary belongs to the "
        "specification rather than to a runner. Phase 2 reports a method it "
        "cannot perform instead of substituting one it can.",
    ),
    Row(
        "evidence_required",
        Verdict.PRESENT,
        "QATestCase.evidence_required",
        Loss.NOT_LOST,
        "A list, empty when the source asks for nothing in particular. "
        "The runner captures screenshots and logs regardless; this is "
        "what the case says it needs.",
    ),
    Row(
        "cleanup",
        Verdict.PRESENT,
        "QATestCase.cleanup",
        Loss.NOT_LOST,
        "A list, usually empty here: prompt rule 25 asks a case to start "
        "clean rather than to clean up after itself.",
    ),
    Row(
        "automation",
        Verdict.PRESENT,
        "QATestCase.automation",
        Loss.NOT_LOST,
        "`AutomationAssessment`: automatable (three-valued, null when "
        "undetermined), suggested tool, and what stands in the way. "
        "Runner-independent on purpose - `phase2.readiness` answers the "
        "same question for one runner against real evidence, and never "
        "writes back.",
    ),
    Row(
        "tags",
        Verdict.PRESENT,
        "QATestCase.tags",
        Loss.NOT_LOST,
        "A list of free labels, empty unless the source gives them.",
    ),
    Row(
        "status",
        Verdict.PRESENT,
        "QATestCase.status",
        Loss.NOT_LOST,
        "`ExecutionStatus`, defaulting to NOT_RUN - which is also what an "
        "older artifact reads back as, correctly, since nothing ran it. Any "
        "other value is refused by the quality gate: nothing in this pipeline "
        "executes a case, so a result here could not have been observed.",
    ),
    Row(
        "actual_result",
        Verdict.PRESENT,
        "QATestCase.actual_result",
        Loss.NOT_LOST,
        "Null, and refused beside `NOT_RUN`: it is written by something "
        "that watched the case run, and nothing in this system runs one.",
    ),
    Row(
        "failure_classification",
        Verdict.PRESENT,
        "QATestCase.failure_classification",
        Loss.NOT_LOST,
        "Null, on the same terms as `actual_result`, and typed as section "
        "15's closed list of eleven causes - which exists so that a locator "
        "or automation fault is never filed as a product defect.",
    ),
    Row(
        "notes",
        Verdict.PRESENT,
        "QATestCase.notes",
        Loss.NOT_LOST,
        "A list - an open question, a caveat, an assumption. Never a place to restate the case.",
    ),
)

#: Fields this project requires that the quoted list does not mention. Recorded
#: so the audit is honest in both directions: a change that adopted the list
#: wholesale would drop the traceability contract.
PROJECT_ADDITIONS = {
    "source_refs": "QATestCase.source_refs",
    "screen_id": "QATestCase.screen_id",
}


def attribute_of(path: str) -> object:
    """Resolve a dotted path like `QATestCase.test_id` against the schemas."""
    models = {
        "CaseAssertion": CaseAssertion,
        "QATestCase": QATestCase,
        "QATestStep": QATestStep,
        "TestSuite": TestSuite,
        "UnitTestCase": UnitTestCase,
    }
    model_name, _, field = path.partition(".")
    model = models[model_name]
    name = field.split(" ")[0].rstrip(",")
    return model.model_fields.get(name)


# --- the audit is internally coherent -----------------------------------------


def test_every_required_field_has_exactly_one_verdict() -> None:
    assert len({row.field for row in REQUIRED}) == len(REQUIRED), "no field twice"
    for row in REQUIRED:
        assert row.note, row.field
        if row.verdict in _ABSENT:
            assert row.carrier == "", row.field
            assert row.loss is not Loss.NOT_LOST, row.field
        else:
            assert row.carrier, row.field
            assert row.loss is Loss.NOT_LOST, row.field


def test_nothing_required_is_absent_any_more() -> None:
    """The audit's own closing state, asserted rather than implied.

    Twenty-five of the twenty-six fields are present and one is a faithful
    mapping, so the parameterised absence test below has no cases left and
    pytest skips it. That is the point it was written to reach - it failed on
    every field added along the way - and this assertion says so out loud, so
    an empty parameter list cannot be mistaken for lost coverage.
    """
    absent = [row.field for row in REQUIRED if row.verdict in _ABSENT]

    assert absent == [], absent
    assert sum(1 for row in REQUIRED if row.verdict is Verdict.MAPPED) == 1
    assert [row.field for row in REQUIRED if row.verdict is Verdict.MAPPED] == ["steps[].input"], (
        "a step's input is its test_data, and a second field would duplicate it"
    )


def test_the_audit_covers_the_quoted_field_list() -> None:
    """Every field the task quoted appears exactly once, and nothing is invented."""
    quoted = {
        "test_id",
        "title",
        "objective",
        "requirement_reference",
        "application_area",
        "test_type",
        "priority",
        "risk",
        "test_level",
        "preconditions",
        "test_data",
        "steps[].step_number",
        "steps[].action",
        "steps[].target",
        "steps[].input",
        "expected_results",
        "assertions[].assertion",
        "assertions[].verification_method",
        "evidence_required",
        "cleanup",
        "automation",
        "tags",
        "status",
        "actual_result",
        "failure_classification",
        "notes",
    }

    assert {row.field for row in REQUIRED} == quoted


# --- and true of the live schemas ---------------------------------------------


@pytest.mark.parametrize(
    "row",
    [row for row in REQUIRED if row.verdict is Verdict.PRESENT],
    ids=lambda row: row.field,
)
def test_a_present_field_really_exists(row: Row) -> None:
    assert attribute_of(row.carrier) is not None, row.carrier


@pytest.mark.parametrize(
    "row",
    [row for row in REQUIRED if row.verdict is Verdict.MAPPED],
    ids=lambda row: row.field,
)
def test_a_mapped_field_really_has_its_carrier(row: Row) -> None:
    """The carrier exists, so the mapping is not aspirational."""
    if "/" in row.carrier or "(" in row.carrier:
        # A structural mapping: the list a case is in, or the order of an array.
        assert "TestSuite" in row.carrier or "steps" in row.carrier, row.carrier
        return
    assert attribute_of(row.carrier) is not None, row.carrier


@pytest.mark.parametrize(
    "row",
    [row for row in REQUIRED if row.verdict in _ABSENT],
    ids=lambda row: row.field,
)
def test_an_absent_field_is_still_absent(row: Row) -> None:
    """Adding one of these must fail this test until its row is updated.

    The point of asserting an absence: a field added without deciding its
    semantics would otherwise slip in silently, and the audit would quietly
    become wrong.
    """
    name = row.field.replace("steps[].", "").replace("assertions[].", "")
    assert name not in QATestCase.model_fields, row.field
    assert name not in QATestStep.model_fields, row.field


def test_the_demonstrated_losses_have_been_closed() -> None:
    """The three fields whose absence cost something are now present.

    The audit recorded `DEMONSTRATED` for exactly three rows, and all three
    have been implemented, so nothing carries that marker any more. What
    remains absent is absent because nothing reads it or because its shape is
    undecided - not because information is being dropped.

    The Phase 2 problem vocabulary is still checked: those diagnostics are how
    an *unresolvable* target or an unsupported verification is reported now
    that both can be stated canonically.
    """
    from app.testgen.phase2 import ProblemKind

    assert {row.field for row in REQUIRED if row.loss is Loss.DEMONSTRATED} == set()
    for field in (
        "steps[].target",
        "assertions[].assertion",
        "assertions[].verification_method",
        "status",
    ):
        row = next(entry for entry in REQUIRED if entry.field == field)
        assert row.verdict is Verdict.PRESENT, field

    kinds = {kind.value for kind in ProblemKind}
    assert {"missing_locator", "ambiguous_locator"} <= kinds
    assert "unsupported_capability" in kinds
    assert "unmappable_expected_result" in kinds


def test_the_project_contract_is_not_dropped_by_adopting_the_list() -> None:
    """Traceability is this project's own requirement and survives any change.

    The quoted list has no field for source evidence, and
    `docs/ARCHITECTURE.md` -> Traceability contract makes it mandatory. A
    schema change that adopted the list literally would delete it, so the
    audit records it as an addition rather than a difference to reconcile.
    """
    for field, carrier in PROJECT_ADDITIONS.items():
        assert attribute_of(carrier) is not None, carrier
        assert field not in {row.field for row in REQUIRED}


# --- backwards compatibility, whatever is added later -------------------------


def test_an_older_approved_case_still_parses_under_the_current_schema() -> None:
    """The compatibility rule any future field has to keep.

    A stored artifact is parsed by `TestSuite.model_validate` every time it is
    read, so a required new field would make every previously approved suite
    unreadable. This pins the shape an older case has: the fields it carries
    today, and nothing more.
    """
    older = {
        "schema_version": 1,
        "qa": [
            {
                "test_id": "QA-001",
                "title": "signs in",
                "category": "positive",
                "screen_id": "login",
                "preconditions": [],
                "steps": [{"action": "Enter the email", "test_data": "a@b.test"}],
                "expected_result": "The dashboard is shown",
                "priority": "high",
                "source_refs": [{"segment_id": "seg_a1b2c3_0001", "confidence": "explicit"}],
            }
        ],
        "developer": [
            {
                "test_id": "UT-001",
                "title": "validates an email",
                "component": "auth",
                "function_under_test": "validate_email",
                "framework": "pytest",
                "assertions": ["rejects a malformed address"],
                "source_refs": [{"segment_id": "seg_a1b2c3_0001", "confidence": "explicit"}],
            }
        ],
    }

    suite = TestSuite.model_validate(older)

    assert suite.qa[0].test_id == "QA-001"
    assert suite.developer[0].assertions == ["rejects a malformed address"]
    # Round-trips: what is read back is what was stored.
    assert TestSuite.model_validate(suite.model_dump(mode="json")) == suite


def test_the_canonical_schema_names_no_runner() -> None:
    """The invariant any new field must not break.

    Runner vocabulary belongs to `app.testgen.phase2.capabilities`. A canonical
    field holding `role=button[name="Save"]` or `goto` would make the testing
    objective depend on one executor, and the next runner would inherit the
    first one's syntax.

    Two checks, because the first alone was too blunt: `target`'s own
    documentation says it is *never* a selector, and a substring search cannot
    tell a prohibition from a dependency. So the syntax tokens are searched
    for, and no field may be *named* after a runner's idea of a target.
    """
    from pathlib import Path

    import app.schemas.testing as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    for forbidden in ("playwright", "role=", "css=", "xpath", "goto("):
        assert forbidden not in source.lower(), forbidden

    for model in (QATestCase, QATestStep, UnitTestCase):
        for name in model.model_fields:
            assert name not in {"selector", "locator", "xpath", "css"}, name
