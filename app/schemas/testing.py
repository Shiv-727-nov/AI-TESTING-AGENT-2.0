"""Generated test contracts (persisted as `test_case_versions.artifact`).

`TestSuite` holds QA (manual/functional) cases and developer (unit) cases.
"""

from collections.abc import Iterator
from typing import Any, ClassVar, Literal, Self

from pydantic import AliasChoices, ConfigDict, Field, model_validator

from app.schemas.common import (
    ContractModel,
    Identifier,
    NonEmptyStr,
    VerbatimStr,
    duplicates,
)
from app.schemas.enums import (
    BehaviorSupport,
    ExecutionStatus,
    FailureClassification,
    Grounding,
    Priority,
    QATestCategory,
)
from app.schemas.flow import Flow
from app.schemas.source import SourceRef, SourceRefs


class QATestStep(ContractModel):
    # `populate_by_name` so the field's own name keeps working beside the
    # alias: `test_data` is what every stored artifact uses.
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    #: Where this step sits in the sequence, from 1. `steps` is an ordered
    #: array and the order is the authority: this is filled from the position
    #: when a case does not carry it, and refused when it disagrees with the
    #: position, so the number and the sequence cannot drift apart.
    step_number: int | None = Field(
        default=None, ge=1, description="Position from 1. Filled from the order if omitted."
    )
    action: NonEmptyStr
    #: What the action acts on, as a string: the control as the approved flow
    #: labels it, or - when the scenario establishes a control the evidence
    #: cannot locate - a description of it.
    #:
    #: **Never a selector, and never a claim of validation.** Whether a target
    #: is one the evidence can actually find is decided downstream by looking
    #: for it, in `app.testgen.phase2.evidence`, rather than by trusting a
    #: declaration here: a case cannot make a control locatable by asserting
    #: that it is. A target that resolves becomes a locator in the runner's own
    #: syntax; one that does not is reported as a locator still to be
    #: discovered, with this description naming what to look for.
    #:
    #: Null for a step that acts on nothing in particular - a scroll, a wait, a
    #: navigation - and for a case written before this field existed.
    target: NonEmptyStr | None = Field(
        default=None, description="The control this step acts on. Never a selector."
    )
    #: What this step enters. The specification calls the field `input`; every
    #: artifact this project has stored calls it `test_data`, so both names
    #: validate and the stored name is unchanged - an alias with a
    #: backward-compatibility job, not a second field.
    #:
    #: `VerbatimStr`, not `NonEmptyStr`: the value is quoted input, and its
    #: surrounding whitespace is part of it. A case that enters
    #: "  Test@Example.com  " to exercise a trimming rule is unexpressible
    #: under a type that strips — the padding vanished at parse time, so the
    #: stored case tested something else.
    #:
    #: **Two values, two meanings, and only one of them is refused.** `null`
    #: says the step enters nothing; a string says what it enters. `""` is a
    #: third spelling of the first and is refused by `VerbatimStr`'s own
    #: `min_length=1` — which is the bound a real run tripped when a model
    #: answered `qa.8.steps.0.test_data` with the empty string for "Enter the
    #: email address". That guard is unchanged.
    #:
    #: **A whitespace-only value is data and is accepted**, which it was not
    #: until a ParcelPilot generation proved the cost. A field validator here
    #: also refused anything that was only padding, by analogy with
    #: `SourceSegment.text`. The analogy does not hold: a segment's text is
    #: prose *about* an application, while this is the input a step types, and
    #: "type only spaces" is an ordinary validation test. The analogy made
    #: that whole class of case unexpressible, and worse than unexpressible —
    #: jointly unsatisfiable with the gate one layer up:
    #:
    #:     action: "Enter only spaces in Sender name and try to save."
    #:       test_data "   "  -> refused here, as blank
    #:       test_data null   -> refused by `app.testgen.quality` as
    #:                           `missing_test_data`: the action consumes an
    #:                           input and nothing defines one
    #:       test_data "x"    -> accepted, and the case no longer tests
    #:                           anything it claims to
    #:
    #: Two paid generations were spent on that contradiction, the second with
    #: the exact failing path and the rejected response in front of the model.
    #: It kept the truthful value both times, which was the right answer.
    #: `app.testgen.quality._INPUT_CLAIMS` remains the authority on whether a
    #: value matches what its action claims about it, and it is unchanged.
    test_data: VerbatimStr | None = Field(
        default=None,
        validation_alias=AliasChoices("test_data", "input"),
        serialization_alias="test_data",
        description=(
            "Input used in this step, exactly as typed — including leading, "
            "trailing or whitespace-only values where those are what the case "
            "enters. Null when the step enters nothing. Accepted as `input` too."
        ),
    )


class CaseAssertion(ContractModel):
    """One observable check a case makes, and how it is to be made.

    `expected_result` says in prose what the case expects; an assertion is one
    checkable part of that, stated separately so a downstream stage reads a
    claim instead of parsing a sentence. A case whose outcome has two halves -
    a message *and* a destination - can say so, which prose could only imply.

    `verification_method` is how the check is performed: against text on a
    screen, a URL, an element's state, an API response, stored data, or by a
    human. It is a free string because the method vocabulary belongs to the
    specification rather than to any runner, and a runner that cannot perform
    the named method must report that rather than substitute one it can.
    """

    assertion: NonEmptyStr = Field(
        description="One observable check, stated so it can be verified."
    )
    verification_method: NonEmptyStr = Field(
        description="How the check is made - UI text, URL, element state, API, data, manual."
    )


class RiskAssessment(ContractModel):
    """Why a case matters: what breaking costs, how likely it is, and why.

    All three are free strings because the scales belong to the specification
    rather than to this code, and a rationale is prose by nature. The whole
    object is optional: a risk nobody can justify from the requirements or the
    evidence is not one to invent.
    """

    impact: NonEmptyStr = Field(description="What it costs if this behaviour breaks.")
    likelihood: NonEmptyStr = Field(description="How likely that is.")
    rationale: NonEmptyStr = Field(description="Why - grounded in the source, not asserted.")


class TestDataSpec(ContractModel):
    """The data a case needs, described once at the case level.

    Not a pytest test class, despite the name.

    Distinct from a step's `input`, and neither replaces the other: this says
    what the case's data *is* ("a locked account and a valid card"), while a
    step says what it types. `secret_references` names secrets held elsewhere -
    a fixture, a vault entry - because a secret's value does not belong in a
    stored artifact.
    """

    __test__: ClassVar[bool] = False

    description: NonEmptyStr = Field(description="What this data is, in one clause.")
    #: Named values, each any JSON type the specification's data classes call
    #: for: a string, a number, a boolean, `null`, an array or a nested object.
    #: Section 11 asks for malformed structures, boundary numbers and missing
    #: values among others, and a string-only map could express none of them.
    values: dict[str, Any] = Field(
        default_factory=dict, description="Named values this case uses. Never a secret."
    )
    secret_references: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Names of secrets held outside the artifact, never their values.",
    )


class AutomationAssessment(ContractModel):
    """Whether this case can be automated, and what stands in the way.

    Runner-independent on purpose: it says what the *case* needs, while
    `app.testgen.phase2.readiness` answers the same question for one runner
    against real evidence. The two are different answers to different
    questions, and the second never writes back into the first.

    `automatable` is three-valued. `None` means undetermined - which is the
    honest default, because nothing in generation has looked for a locator.
    """

    automatable: bool | None = Field(
        default=None, description="True, false, or null when undetermined."
    )
    suggested_tool: NonEmptyStr | None = Field(
        default=None, description="The kind of tool that would run it, if one would."
    )
    automation_notes: NonEmptyStr | None = Field(
        default=None,
        description=(
            "What stands in the way: a locator to discover, a capability no "
            "runner has, or a judgement only a human can make."
        ),
    )


class QATestCase(ContractModel):
    test_id: Identifier = Field(description="Unique across the whole suite.")
    title: NonEmptyStr
    #: What behaviour or risk the case verifies, where the title alone does not
    #: say it. Null rather than a restatement of the title.
    objective: NonEmptyStr | None = Field(
        default=None, description="The behaviour or risk being verified."
    )
    #: The requirement this case comes from, or the exploratory objective it
    #: pursues. Null unless the source actually names one: this project traces
    #: to segments (`source_refs`), and minting an identifier the source never
    #: used would be inventing a requirement.
    requirement_reference: NonEmptyStr | None = Field(
        default=None,
        description="Requirement ID or exploratory objective, if the source names one.",
    )
    #: The functionality under test, which is not the same thing as the screen
    #: it starts on: "checkout totals" is an area, `cart.html` is a location.
    #: Null when the source names no coarser grouping than the screen.
    application_area: NonEmptyStr | None = Field(
        default=None, description="The functionality or component under test."
    )
    #: The primary category, and the one every existing gate and export reads.
    category: QATestCategory
    #: Every category that applies, primary first. A case can be negative *and*
    #: a boundary case, and reducing that to one loses coverage information.
    #: Filled with `[category]` when a case does not carry it, which is exactly
    #: what a single-category case means.
    test_type: list[QATestCategory] = Field(
        default_factory=list, description="All applicable categories, primary first."
    )
    #: What kind of claim `expected_result` is - stated, derived, still being
    #: explored, or an open question for a human. Previously unexpressible: a
    #: case asserting a deterministic outcome looked the same whether the source
    #: said so or whether nobody knew, and a reviewer could only tell by reading
    #: every segment it cited.
    #:
    #: **No default.** A suite stored before this field existed carries nothing
    #: here, which is the truthful reading - it was never asked - and inventing
    #: a value would be a claim this project never made. Newly generated suites
    #: must state one, so the absence cannot quietly become the normal case.
    behavior_support: BehaviorSupport | None = Field(
        default=None,
        description=(
            "Whether the expected result is stated by the source, derived from "
            "it, exploratory, or an open question needing clarification."
        ),
    )
    #: Where the case sits in the test pyramid - UI, API, integration, system,
    #: performance, security, or another level the source justifies. A free
    #: string because the list is open, and **not** the same question as which
    #: list of the suite a case is in: `qa` versus `developer` is who runs it,
    #: this is what is being exercised.
    test_level: NonEmptyStr | None = Field(
        default=None, description="UI, API, integration, system, performance, security, ..."
    )
    screen_id: Identifier = Field(description="Flow screen the test starts on.")
    preconditions: list[NonEmptyStr] = Field(default_factory=list)
    #: The data this case needs, as a whole. A step's `test_data` is what that
    #: step types; neither overwrites the other.
    test_data: TestDataSpec | None = Field(
        default=None, description="Case-level data. Step inputs stay on their steps."
    )
    steps: list[QATestStep] = Field(min_length=1, description="In execution order.")
    #: The case's outcome in prose, and the field every stored artifact
    #: carries. Kept as the primary statement: `expected_results` is the
    #: canonical list, and this is its first entry.
    expected_result: NonEmptyStr
    #: Every observable outcome the case expects. Filled with
    #: `[expected_result]` when a case does not carry it - a one-outcome case
    #: is what an older artifact actually described - and the first entry must
    #: be `expected_result`, so the two cannot disagree.
    expected_results: list[NonEmptyStr] = Field(
        default_factory=list, description="All observable outcomes, the prose one first."
    )
    #: The checkable parts of `expected_result`, where the source establishes
    #: them. Empty is legitimate and common: a case whose outcome nothing can
    #: verify from the available evidence keeps its objective in
    #: `expected_result` and declares no assertion, which is the honest answer
    #: and the one `app.testgen.phase2.readiness` reads as "not ready".
    assertions: list[CaseAssertion] = Field(
        default_factory=list,
        description="Observable checks this case makes. Empty when none is justified.",
    )
    priority: Priority
    #: What breaking this behaviour costs and how likely that is. Null unless
    #: the requirements or the evidence support an assessment: a risk rating
    #: nobody can justify is decoration.
    risk: RiskAssessment | None = Field(
        default=None, description="Impact, likelihood and the reasoning, when justified."
    )
    #: What a run should capture - a screenshot, a log, a response body. Empty
    #: when the source asks for nothing in particular.
    evidence_required: list[NonEmptyStr] = Field(default_factory=list)
    #: What has to be undone afterwards. Empty is the common case here: prompt
    #: rule 25 asks each case to start clean rather than clean up.
    cleanup: list[NonEmptyStr] = Field(default_factory=list)
    #: Whether this case can be automated and what stands in the way, in
    #: runner-independent terms. Phase 2 answers the same question per runner.
    automation: AutomationAssessment | None = Field(default=None)
    #: Free labels for grouping. Empty unless the source gives them.
    tags: list[NonEmptyStr] = Field(default_factory=list)
    #: What is known about this case having been run. Generation may only
    #: produce `NOT_RUN`, and `app.testgen.quality` refuses anything else from
    #: a generated suite: a model that writes a test has not executed it, and
    #: a stored artifact claiming otherwise would be a passing test nobody ran.
    status: ExecutionStatus = Field(
        default=ExecutionStatus.NOT_RUN,
        description="Execution state. New cases are NOT_RUN.",
    )
    #: What actually happened, written only by something that watched the case
    #: run. Null everywhere in this system, because nothing here runs one - and
    #: the validator below refuses a result beside `NOT_RUN`.
    actual_result: str | None = Field(default=None)
    #: Why it failed, from the specification's closed list - which exists so
    #: that an automation or locator fault is never filed as a product defect.
    #: Written by something that watched the case run, so `null` here.
    failure_classification: FailureClassification | None = Field(default=None)
    #: Anything a reader needs that no other field holds - an open question, a
    #: caveat, an assumption. Empty by default; never a place to restate the
    #: case.
    notes: list[NonEmptyStr] = Field(default_factory=list)
    source_refs: SourceRefs

    @model_validator(mode="after")
    def _complete_canonical_fields(self) -> Self:
        """Fill the plural forms, number the steps, and refuse contradictions.

        Three fills, each of which is what the singular form already *meant*,
        so an older artifact gains no claim it did not make:

        * `test_type` becomes `[category]`;
        * `expected_results` becomes `[expected_result]`;
        * each step's `step_number` becomes its position, from 1.

        And three refusals, because a case that disagrees with itself is worse
        than one that is merely sparse: a `test_type` that omits the primary
        `category`, an `expected_results` whose first entry is not
        `expected_result`, a `step_number` that is not the step's position, and
        a result reported beside `NOT_RUN`.
        """
        problems: list[str] = []

        if not self.test_type:
            self.test_type = [self.category]
        elif self.category not in self.test_type:
            problems.append(
                f"test_type {[t.value for t in self.test_type]} omits the primary "
                f"category {self.category.value!r}"
            )

        if not self.expected_results:
            self.expected_results = [self.expected_result]
        elif self.expected_results[0] != self.expected_result:
            problems.append(
                "expected_results[0] must be expected_result; they describe the "
                "same outcome and two spellings of it would disagree"
            )

        for position, step in enumerate(self.steps, start=1):
            if step.step_number is None:
                step.step_number = position
            elif step.step_number != position:
                problems.append(
                    f"steps[{position - 1}].step_number is {step.step_number}, "
                    f"but the step is at position {position}; the order is the "
                    "authority"
                )

        if self.status is ExecutionStatus.NOT_RUN and (
            self.actual_result is not None or self.failure_classification is not None
        ):
            problems.append(
                "a case that has not run has no actual_result and no "
                "failure_classification; both are written by something that "
                "watched it execute"
            )

        if problems:
            raise ValueError("; ".join(problems))
        return self


class UnitTestCase(ContractModel):
    test_id: Identifier = Field(description="Unique across the whole suite.")
    title: NonEmptyStr
    #: **Optional, and this is deliberate.** These three name an implementation,
    #: and no modality this project ingests is source code - so nothing a flow
    #: is reconstructed from can establish that a function exists, what it is
    #: called or which framework tests it. Requiring them obliged every
    #: developer case to invent all three: one real run produced
    #: `PricingEngine.calculateDisplayedPrice` on a `jest` framework from a web
    #: walkthrough. A case that has not looked at code may now say nothing here
    #: and state its `grounding` instead, which is the honest form the contract
    #: previously had no way to express.
    component: NonEmptyStr | None = None
    function_under_test: NonEmptyStr | None = None
    framework: NonEmptyStr | None = Field(
        default=None, description="Free-form, e.g. pytest, jest, vitest, junit."
    )
    #: Whether the names above were read or guessed. Defaults to
    #: `discovery_required`, which is what is true of a case that never said -
    #: so an artifact stored before this field existed reads as the discovery
    #: requirement it always was, and no stored row has to change.
    grounding: Grounding = Field(
        default=Grounding.DISCOVERY_REQUIRED,
        description=(
            "Whether implementation code was actually inspected. Only use "
            "'inspected' when it was; the default says it was not."
        ),
    )
    file_path_hint: NonEmptyStr | None = None
    setup: list[NonEmptyStr] = Field(default_factory=list)
    assertions: list[NonEmptyStr] = Field(min_length=1)
    mocks_needed: list[NonEmptyStr] = Field(default_factory=list)
    screen_id: Identifier | None = Field(default=None, description="Related flow screen, if any.")
    #: Same rule as a QA case: written is not run.
    status: ExecutionStatus = Field(
        default=ExecutionStatus.NOT_RUN,
        description="Execution state. New cases are NOT_RUN.",
    )
    source_refs: SourceRefs


class TestSuite(ContractModel):
    # Not a pytest test class, despite the name.
    __test__: ClassVar[bool] = False

    schema_version: Literal[1] = 1
    qa: list[QATestCase] = Field(default_factory=list)
    developer: list[UnitTestCase] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_suite(self) -> Self:
        problems: list[str] = []
        if not self.qa and not self.developer:
            problems.append("test suite must contain at least one QA or developer test case")
        if dupes := duplicates(t.test_id for t in [*self.qa, *self.developer]):
            problems.append(f"duplicate test_id(s): {dupes}")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def iter_source_refs(self) -> Iterator[SourceRef]:
        for case in [*self.qa, *self.developer]:
            yield from case.source_refs

    def referenced_segment_ids(self) -> set[str]:
        return {ref.segment_id for ref in self.iter_source_refs()}

    def referenced_screen_ids(self) -> set[str]:
        ids = {case.screen_id for case in self.qa}
        ids.update(case.screen_id for case in self.developer if case.screen_id is not None)
        return ids

    def unknown_screen_ids(self, flow: Flow) -> set[str]:
        """Screen IDs the suite references that the given flow does not define."""
        return self.referenced_screen_ids() - {screen.screen_id for screen in flow.screens}
