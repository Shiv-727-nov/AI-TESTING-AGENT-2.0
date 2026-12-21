"""Wire contracts for a stored test-suite version and one generation run (M5).

Deliberately minimal: what M5 needs *before* an endpoint exists is the contract
`app.testgen.versioning.version_summary` projects a `test_case_versions` row
onto, and the envelope `app.testgen.service` returns. Request bodies, and the
review and approval envelopes, arrive with the steps that serve them — exactly
as `app.flow.schemas` grew alongside M3 and M4.

These are **wire contracts only**. A `test_case_versions.artifact` holds
exactly the `app.schemas.TestSuite` dump and nothing else, because the stored
artifact is read back with `TestSuite.model_validate`, and `TestSuite` forbids
extra keys. Generation metadata therefore lives in `processing_runs` and
`llm_calls`, never in the artifact.

`RunStatus`, `LLMCallSummary` and `TraceabilityReport` are **imported** from
`app.flow.schemas` rather than redefined. They describe a processing run, a
provider call and a traceability report — none of which is specific to flows —
and a second copy would be a second thing to keep in step with the validator.
Nothing in `app.flow.schemas` is modified by importing it.

Like `app.testgen.traceability` and `app.testgen.prompt`, this module imports
no SQLAlchemy and no vendor SDK: `Origin` is the pure mirror of
`ArtifactOrigin` that `app.artifacts.traceability` already owns.
"""

from datetime import datetime
from typing import Any, ClassVar
from uuid import UUID

from pydantic import Field

from app.artifacts.traceability import Origin
from app.flow.schemas import (
    ApprovalRecordSummary,
    ApprovalRequest,
    CreatedBy,
    LLMCallSummary,
    RunStatus,
    TraceabilityReport,
)
from app.schemas.common import ContractModel, NonEmptyStr
from app.schemas.enums import BehaviorSupport
from app.schemas.source import SourceRef
from app.schemas.testing import (
    CaseAssertion,
    QATestCase,
    RiskAssessment,
    TestSuite,
    UnitTestCase,
)

__all__ = [
    "ApprovedTestSuiteDetail",
    "GenerateTestsRequest",
    "GenerateTestsResponse",
    "GeneratedTestSuite",
    "TestSuiteApprovalRequest",
    "TestSuiteApprovalResponse",
    "TestSuiteEditRequest",
    "TestSuiteVersionDetail",
    "TestSuiteVersionSummary",
    "summarize_suite",
]

#: Reused verbatim, not redefined. The body of an approval is `version_no`,
#: `action`, `actor` and `comment` whatever artifact is being approved, and
#: `approval_records` is one polymorphic table — a second copy of the contract
#: would be a second thing to keep in step with the first. Aliased so a reader
#: of this module sees the name in its own vocabulary, exactly as
#: `PromptContext` aliases `FlowPromptContext`.
TestSuiteApprovalRequest = ApprovalRequest


class GeneratedQATestCase(QATestCase):
    """A QA case as a **model** must return it: `source_refs` is mandatory.

    `app.schemas.QATestCase` declares `source_refs` through `SourceRefs`, which
    carries `default_factory=list` - right for the stored and reviewed
    contract, because a human-edited suite may legitimately hold a case the
    source does not state, and `check_traceability` exempts a human origin from
    `missing_refs` for exactly that reason.

    It was wrong as the schema handed to a model, and the failure is the same
    one `GeneratedTestSuite` already documents for the `developer` key: a field
    with a default is not in the JSON schema's `required` array, so
    schema-constrained decoding is free to omit it. A real run against a
    three-screen flow returned **fifteen QA cases with no `source_refs` at
    all** - 17 claims, 2 with refs, both of them developer cases - and the
    traceability gate rejected the suite with 422 and fifteen `missing_refs`.
    The repair round was spent and the second attempt was constrained by the
    same permissive schema, so it omitted them again.

    Nothing about the prompt was the cause, which is worth recording. Rule 1
    and the task line both say to cite, the repair prompt resends the whole
    catalogue and says "Every QA and developer case still needs at least one
    entry in `source_refs`", and the catalogue the model was shown is exactly
    the set the validator allows. The instruction was there; the *shape* the
    decoder was constrained to did not ask for the field.

    So this re-declares it **with no default**, which puts it in `required`.
    `app.llm.gemini.gemini_response_schema` keeps `required`, so the decoder
    must emit the key - and that alone is the whole fix for the measured
    failure.

    **It deliberately does not add `min_length=1`**, which was the first
    attempt. A minimum would make a literal `"source_refs": []` a *parse*
    error, and a parse error is the wrong place to catch this: the provider
    seam raises `LLMError` with "output did not validate against the requested
    schema", which names no case and carries no catalogue. The traceability
    gate, one step later, reports `missing_refs` per case with the path, and a
    `TraceabilityError` is repairable - so the repair prompt goes out with the
    exact cases to fix *and* the full SOURCE SEGMENTS catalogue resent.
    Keeping the empty list parseable keeps the better diagnostic, and the gate
    is the arbiter it has always been.

    **Nothing downstream changes.** A `GeneratedQATestCase` *is* a
    `QATestCase`, so the validators, `append_version` and the stored artifact
    are untouched, and every suite already stored reads back through the
    permissive contract exactly as before. This narrows what a model may
    return; it does not touch what is accepted.
    """

    __test__: ClassVar[bool] = False

    source_refs: list[SourceRef] = Field(
        description=(
            "The segments this case rests on. Mandatory: cite at least one "
            "segment ID from the SOURCE SEGMENTS catalogue, copied verbatim. "
            "Never invent an ID and never cite one the catalogue does not list."
        ),
    )

    #: The same defect, two fields over. A run against the authentication flow
    #: cleared traceability - `source_refs` was required by then and every case
    #: cited - and was refused by the quality gate with `missing_assertions` on
    #: all fifteen cases, `thin_objective` on all fifteen, and `thin_risk` on
    #: the five marked critical or high.
    #:
    #: Both of these were optional for the same reason `source_refs` was:
    #: `objective` is `NonEmptyStr | None = None` and `assertions` carries
    #: `default_factory=list`, so neither reached the decoder's `required`
    #: array and both were simply left out. The previous run on a different
    #: flow *did* fill `assertions` - which is what an optional field looks
    #: like, filled or not depending on the request.
    #:
    #: Required here, and deliberately without a minimum on `assertions`: the
    #: same reasoning as `source_refs`. A `min_length` would turn
    #: `"assertions": []` into a parse error whose message names no case, while
    #: letting it parse hands it to `missing_assertions`, which reports the
    #: path per case and is repairable.
    objective: NonEmptyStr = Field(
        description=(
            "What this case verifies, in one clause - the behaviour or risk it "
            "establishes. Mandatory. Do not repeat the title: that states no "
            "more than the title already did."
        ),
    )
    assertions: list[CaseAssertion] = Field(
        description=(
            "The checkable parts of `expected_result`, one object each, with "
            "`verification_method` saying how the check is made. Mandatory for "
            "any case that is not exploratory: a readable expected result is "
            "for a human, an assertion is what verifies it. If the evidence "
            "cannot establish the outcome, mark the case `exploratory` rather "
            "than inventing a check."
        ),
    )

    #: **Required, and nullable.** The third field to be omitted by a
    #: constrained decoder, and the one that could not be fixed the same way as
    #: the first two: `risk` is owed only by a case claiming `critical` or
    #: `high`, and `gemini_response_schema` emits no conditional keywords, so
    #: "required of every case" and "optional" were the only choices on offer.
    #:
    #: Declaring it `RiskAssessment | None` with no default is the third
    #: option, and it is the right one: `risk` enters `required`, so the
    #: decoder must emit the key, while `null` stays a legal value for a case
    #: that does not owe one. The model is forced to *decide* rather than
    #: allowed to leave the field out - which is the whole difference between
    #: this and the previous optional declaration, under which five
    #: critical/high cases arrived with no risk at all.
    #:
    #: It remains `thin_fields` that decides whether `null` was an acceptable
    #: answer, because that depends on the priority the case chose, and no
    #: schema here can express the dependency.
    risk: RiskAssessment | None = Field(
        description=(
            "Why this case matters: impact, likelihood, and a rationale the "
            "source supports. Required for any case marked `critical` or "
            "`high`. Use null for `medium` and `low` - and if you cannot "
            "ground the rationale for an urgent case, mark it `medium` or "
            "`low` and use null rather than inventing one."
        ),
    )

    #: **The last three of the class, and the reason this block exists.** Five
    #: separate real runs have now failed on the same mechanism, one field at a
    #: time: `developer`, then `source_refs`, then `objective` and
    #: `assertions`, then `risk`, and finally these. Each was declared with a
    #: default, so none entered the JSON schema's `required` array, so a
    #: constrained decoder was free to omit it - and whether it did varied by
    #: request, which is why the failures arrived one at a time rather than all
    #: at once.
    #:
    #: `application_area` is here although the run that prompted it reported
    #: only `behavior_support` and `test_level`. It was populated that time and
    #: absent nowhere yet, but it is blocking at the generation gate on exactly
    #: the same terms, declared optional on exactly the same terms, and
    #: `assertions` had also been populated once before it was not. Leaving one
    #: member of the class optional would schedule a sixth run.
    #:
    #: Every field the generation gate blocks on is now required here, and
    #: `test_the_generation_schema_requires_every_blocking_field` holds that
    #: invariant open rather than relying on this list staying complete.
    #:
    #: None of them is nullable: unlike `risk`, each is owed by every case
    #: unconditionally, so there is no honest `null` to allow.
    application_area: NonEmptyStr = Field(
        description=(
            "The functionality under test - 'checkout totals', 'record "
            "editing' - which is not the screen the case starts on. Mandatory."
        ),
    )
    test_level: NonEmptyStr = Field(
        description=(
            "What the case actually exercises: UI, API, integration, system, "
            "performance, security, or another level the flow justifies. "
            "Mandatory, and derived from the case's own scope - a browser "
            "walkthrough is UI, a case that drives an endpoint the source "
            "documents is API. Do not label a case `API` or `integration` "
            "unless the approved flow and the case's steps support it."
        ),
    )
    behavior_support: BehaviorSupport = Field(
        description=(
            "What kind of claim `expected_result` is. Mandatory. `explicit` "
            "only when a segment you cite *states* that outcome - at least one "
            "cited segment must be `explicit`; `derived` when it follows from "
            "something stated; `exploratory` when the case exists to find out; "
            "`clarification_required` when a human must answer first. Never "
            "label an inference `explicit`."
        ),
    )


class GeneratedUnitTestCase(UnitTestCase):
    """The same rule for a developer case, for the same reason.

    The measured failure was in the QA list - both developer cases in that run
    did cite - but the contract is identical on both sides: `walk_claims`
    yields every case and `check_traceability` holds that "every claim requires
    refs". Leaving one half permissive would mean the next run could fail the
    same way in the other list.
    """

    __test__: ClassVar[bool] = False

    #: `assertions` is already required on `UnitTestCase` (`min_length=1`), so
    #: only the citation needed re-declaring here.

    source_refs: list[SourceRef] = Field(
        description=(
            "The segments this case rests on. Mandatory: cite at least one "
            "segment ID from the SOURCE SEGMENTS catalogue, copied verbatim."
        ),
    )


class GeneratedTestSuite(TestSuite):
    """The output contract for **generation only**: both kinds, both non-empty.

    `app.schemas.TestSuite` is the stored and reviewed contract, and it is
    permissive on purpose: each list defaults to empty and the model validator
    asks only that *one* of them be filled. That is right for a human edit — a
    reviewer may legitimately end up with a QA-only suite — and it is what the
    M1 contract tests pin.

    It was wrong as the schema handed to a model. A real run returned a suite
    of QA cases and no `developer` key at all, which validated: the field has
    `default_factory=list`, so it is not in the JSON schema's `required` array,
    so schema-constrained decoding was free to omit it. The model had six
    stated maximums and no minimum anywhere.

    This subclass fixes that at the only layer that can: it re-declares both
    lists as **required, with at least one item**, and
    `app.testgen.service` passes it as `schema=` to the provider. Two
    independent effects, and both are needed because they land in different
    places:

    * `required` reaches the model. `app.llm.gemini.gemini_response_schema`
      keeps `required`, so Gemini's decoder must emit both keys.
    * `min_length` does **not** reach the model — that module strips
      `minItems` deliberately, because a large bound was rejected semantically
      with a bare 400. Pydantic still enforces it on parse, so a literal
      `"developer": []` is caught at the provider boundary.

    Nothing downstream changes. A `GeneratedTestSuite` *is* a `TestSuite`, so
    the service's validators, `append_version` and the stored artifact are
    untouched, and the artifact reads back through the permissive contract as
    it always did.

    The service's own `missing_case_kinds` check stays as well. This narrows
    what a model may return; that decides what the service accepts, and a
    deterministic gate is not something to replace with a vendor's compliance.

    The same defect recurred in `source_refs`, then in `objective` and
    `assertions`, and is fixed the same way each time - see
    `GeneratedQATestCase`.

    **`risk` is deliberately *not* required**, although it was the third
    finding of that run. It is owed only by a case claiming `critical` or
    `high` priority, and a JSON schema cannot express that here: conditional
    keywords (`if`/`then`, `allOf`) are not something
    `app.llm.gemini.gemini_response_schema` emits, so the only schema-level
    options are "required for every case" or "optional". Requiring it
    everywhere would oblige a `low`-priority case to carry an impact,
    likelihood and rationale it does not need - which the contract does not ask
    for and which would invite exactly the fabricated justification the rule
    exists to prevent. So `risk` stays conditional and is enforced where it can
    be judged: `app.testgen.semantics.thin_fields` blocks a critical/high case
    without it at generation, the prompt names the honest alternative (lower the
    priority), and the repair instruction now says both.
    """

    __test__: ClassVar[bool] = False

    #: Keep `minLength` in the schema sent to the provider, for this request
    #: only. A live run answered `qa.8.steps.0.test_data` with `""`, which
    #: `VerbatimStr` refuses with `string_too_short` — and the bound never
    #: reached the decoder, because `app.llm.gemini` drops every length keyword
    #: by default. The reduction is right to be careful: a *large* `minItems`
    #: was refused outright by constrained decoding. `minLength: 1` is the
    #: smallest bound there is, in the regime where `minItems: 1` had always
    #: been accepted, and `tests/test_provider_schema.py` checks the emitted
    #: schema against the SDK's own converter on both endpoints.
    #:
    #: Scoped to generation on purpose. Flow reconstruction sends exactly what
    #: it sent before, because it declares no `provider_schema_keep` — see
    #: `test_the_flow_schema_is_unchanged_by_the_opt_in`.
    #:
    #: Pydantic is still the authority: this narrows what the model may return
    #: and changes nothing about what is accepted.
    provider_schema_keep: ClassVar[tuple[str, ...]] = ("minLength",)

    #: The stricter case models, so `source_refs` is in the schema's `required`
    #: array for every case the model writes. See `GeneratedQATestCase`.
    qa: list[GeneratedQATestCase] = Field(
        min_length=1,
        description="Manual/functional cases. At least one is mandatory.",
    )
    developer: list[GeneratedUnitTestCase] = Field(
        min_length=1,
        description=(
            "Unit cases against one function each. At least one is mandatory — "
            "this section is not optional and must not be omitted."
        ),
    )


class GenerateTestsRequest(ContractModel):
    """The body of one test-generation request.

    One optional field, deliberately. Everything else generation needs it
    resolves itself: the flow is whichever one a human approved, and the
    segments are the project's. There is nothing for a caller to choose, so
    nothing is offered — an empty body (`{}`) is the normal request.

    `document_ids` is **not** offered, unlike `ReconstructRequest`'s: a suite is
    written against an approved flow, and that flow was reconstructed from a
    scope already fixed at approval time. Letting a caller narrow the segment
    catalogue afterwards would mean a suite whose citations cover less source
    than the flow it tests, with no record of why.
    """

    created_by: CreatedBy | None = Field(
        default=None,
        description=(
            "Who to attribute the version to. Defaults to `ai:{model}`, naming "
            "the model that generated it."
        ),
    )
    screen_ids: list[str] | None = Field(
        default=None,
        description=(
            "Cover only these screens of the approved flow. Omit for the whole "
            "flow, which is the normal request and the previous behaviour. "
            "Offered because the case limits make a large flow unaskable as a "
            "whole - five minimum cases across 150 screens cannot fit a "
            "100-case suite or a 16,000-token response - and the alternative to "
            "naming a subset was abandoning the flow. The subset must be stated: "
            "nothing is ever chosen or trimmed on the caller's behalf, and the "
            "stored version records what it covers so a partial suite cannot be "
            "read as covering everything. A screen the approved flow does not "
            "declare is a 422 before any provider call."
        ),
    )


class TestGenPreflight(ContractModel):
    """Whether tests can be generated for this project, and what it would cost.

    Answered without a provider call, so the two questions that used to be
    answerable only by paying - "will the limits even allow this?" and "is there
    budget for it?" - are answerable first.
    """

    project_id: UUID
    flow_version_id: UUID
    flow_version_no: int = Field(ge=1)
    screen_count: int = Field(ge=0, description="Screens in the approved flow.")
    screen_ids: list[str] = Field(
        default_factory=list, description="Every screen id a request may name."
    )
    cited_segment_count: int = Field(
        ge=0, description="Segments the approved flow cites; the prompt carries these."
    )
    #: Additive and defaulted, so a client written against the previous shape
    #: keeps working and a response without the policy reads as zero.
    directive_segment_count: int = Field(
        default=0,
        ge=0,
        description=(
            "Test-relevant segments the approved flow does NOT cite, carried as "
            "TEST-GENERATION DIRECTIVES. Zero unless "
            "TESTGEN_INCLUDE_TEST_RELEVANT_SEGMENTS is on. They lengthen the "
            "prompt, so a non-zero count means `estimated_cost` differs from "
            "what the flow-cited catalogue alone would cost."
        ),
    )
    source_scope: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The catalogue policy in force and why each admitted segment is in "
            "the request, with a count of those left out. This is a statement "
            "about the request only - claim coverage, segment citation "
            "coverage, requirement coverage and test coverage remain four "
            "separate measurements, reported by "
            "GET /projects/{id}/flow/source-coverage."
        ),
    )
    satisfiable: bool = Field(
        description=(
            "Whether a whole-flow request would be accepted. False means it would "
            "be refused before any paid call - see `max_screens_per_request`."
        )
    )
    max_screens_per_request: int = Field(
        ge=0,
        description=(
            "The largest number of screens one request can cover, from the case "
            "limits and the response ceiling together."
        ),
    )
    suggested_screen_subsets: list[list[str]] = Field(
        default_factory=list,
        description=(
            "This flow's screens partitioned into requests that would each be "
            "accepted. Empty when a whole-flow request already fits."
        ),
    )
    required_total_cases: int = Field(
        ge=0, description="Fewest cases a whole-flow suite would have to contain."
    )
    max_total_cases: int = Field(ge=0)
    planned_calls: int = Field(
        ge=0, description="Provider calls a generation may make: one, plus one repair."
    )
    estimated_cost: float = Field(
        ge=0,
        description=(
            "What those calls could cost at their ceilings, in LLM_PRICE_CURRENCY. "
            "A worst case, not a forecast: output is priced at the full allowance."
        ),
    )
    budget_remaining: float = Field(
        description="What may safely be committed, across the budget levels that apply."
    )
    budget_enforced: bool = Field(
        default=False,
        description=(
            "Whether a cost ceiling may actually REFUSE this generation. When "
            "false, `fits_budget` is an advisory arithmetic comparison and "
            "nothing will be blocked by it - read it as 'this is what the run "
            "is estimated to cost against the configured ceiling', not as "
            "'this request will be rejected'. Mirrors Settings."
            "llm_budget_enforced, which is the single place the deployment "
            "states that policy."
        ),
    )
    fits_budget: bool = Field(description="Whether the remaining allowance covers the whole plan.")
    #: The ceiling each planned call will actually be sent with, per purpose.
    #: Additive and defaulted. Reported because a mismatch between the two used
    #: to be invisible here: a live run was generated at 40,000 and repaired at
    #: 16,000, and the repair truncated at 15,983 with MAX_TOKENS. Preflight
    #: priced that plan correctly and still could not show that it could not
    #: succeed.
    output_token_ceilings: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Effective max_output_tokens per planned purpose. A repair returns "
            "the whole corrected suite, so a repair ceiling below the generation "
            "ceiling cannot hold what the first call was allowed to produce."
        ),
    )
    cost_basis: str = Field(
        description="That these figures are application-estimated, not provider-billed."
    )
    currency: str = "INR"


class CoverageScopeReport(ContractModel):
    """What a generated suite claims to cover, stated rather than implied.

    Carried on the response and stored on the version. A partial suite that does
    not say it is partial is worse than no suite: a reviewer approving it, or a
    later reader counting cases per screen, would both conclude the whole flow
    had been tested.
    """

    kind: str = Field(description="`whole_flow` or `screen_subset`.")
    partial: bool = Field(
        description="True when the approved flow has screens this suite does not cover."
    )
    flow_screen_count: int = Field(ge=0, description="Screens in the approved flow.")
    covered_screen_count: int = Field(ge=0)
    covered_screen_ids: list[str] = Field(default_factory=list)
    uncovered_screen_ids: list[str] = Field(
        default_factory=list,
        description="Screens of the approved flow still without tests.",
    )


class TestSuiteVersionSummary(ContractModel):
    """One row of `test_case_versions`, without the artifact itself.

    The shared columns match `app.flow.schemas.FlowVersionSummary` field for
    field, because `app.artifacts.versioning.version_fields` supplies them to
    both. Only the three count fields are artifact-specific.
    """

    # Not a pytest test class, despite the name — the same guard
    # `app.schemas.testing.TestSuite` carries, so that importing this contract
    # into a test module does not raise a collection warning.
    __test__: ClassVar[bool] = False

    id: UUID
    version_no: int = Field(ge=1, description="Matches the version_no >= 1 check constraint.")
    parent_version_id: UUID | None = None
    origin: Origin
    is_current: bool
    created_by: str
    created_at: datetime
    qa_count: int = Field(ge=0)
    developer_count: int = Field(ge=0)
    cited_segment_count: int = Field(ge=0)


def summarize_suite(suite: TestSuite) -> dict[str, int]:
    """The artifact-specific count fields of a suite version summary.

    Passed to `app.artifacts.versioning.version_summary` as its `summarize`
    callback, the way `app.flow.schemas.summarize_flow` is.
    `referenced_segment_ids` de-duplicates, so the count is distinct segments
    cited, not citations made — the same thing `cited_segment_count` means on a
    flow.
    """
    return {
        "qa_count": len(suite.qa),
        "developer_count": len(suite.developer),
        "cited_segment_count": len(suite.referenced_segment_ids()),
    }


class TestSuiteVersionDetail(TestSuiteVersionSummary):
    """A test-suite version together with its validated artifact."""

    __test__: ClassVar[bool] = False

    test_suite: TestSuite


class QualityWarning(ContractModel):
    """One non-blocking quality finding, addressed to the case that carries it.

    The response half of `app.testgen.quality`'s two severities. An error ends
    the run and is reported as a `TestSuiteQualityError`; a warning is a real
    signal that the gate cannot prove, so it travels with the suite it was
    found in rather than being dropped on the floor. `kind` is the stable slug
    a caller may group by; `detail` names the case's problem and, where the
    check found one, the evidence the case could have used.
    """

    __test__: ClassVar[bool] = False

    path: str = Field(description="Where in the artifact, e.g. qa[3].expected_result.")
    test_id: str
    kind: str = Field(description="Stable slug, e.g. lost_exact_text.")
    detail: str


class GenerateTestsResponse(ContractModel):
    """What one test-generation run produced, and what it cost.

    The counterpart of `app.flow.schemas.ReconstructResponse`, and shaped like
    it so an eventual endpoint reads the same way: the run, the artifact
    summary, the traceability report that admitted it, and the provider cost.
    """

    processing_run_id: UUID
    status: RunStatus
    test_suite_version: TestSuiteVersionSummary
    traceability: TraceabilityReport
    #: Findings that did not block the run. Empty by default and additive, so a
    #: client written against the previous shape keeps working.
    quality_warnings: list[QualityWarning] = Field(
        default_factory=list,
        description="Non-blocking quality findings, one per affected case.",
    )
    llm: LLMCallSummary
    #: What this suite covers. Additive and always present from now on; a client
    #: written against the previous shape ignores it, and a whole-flow run
    #: reports `kind="whole_flow"`, which is what every earlier run was.
    coverage_scope: CoverageScopeReport | None = None
    #: Which source segments the generator was shown and why, including any
    #: TEST-GENERATION DIRECTIVES. Additive and defaulted: a run made before the
    source_coverage: dict[str, Any] | None = Field(
        default=None,
        description=(
            "What the suite covers of the eligible source evidence, counted "
            "from validated citations: the behaviour-bearing denominator, the "
            "unique segments covered, the uncovered segment IDs, what was "
            "excluded and why, which segments need human review, and whether "
            "the configured policy was met. Never the model's own estimate. "
            "`None` only for a response built before the audit existed."
        ),
    )
    #: policy existed, or with it off, reports `policy: "flow_cited_only"` or
    #: nothing at all, and a client written against the previous shape ignores
    #: it. Not a coverage metric — see `source_coverage` above and
    #: `app.flow.source_coverage` for those.
    source_scope: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The catalogue policy this suite was generated under, and the "
            "reason each admitted segment was included."
        ),
    )
    #: What the run cost and what remains, so a caller can decide whether to
    #: take the next step without a second request. Estimated by this
    #: application from recorded tokens - not the provider's invoice.
    budget: dict[str, Any] | None = Field(
        default=None,
        description=(
            "This run's estimated spend and the remaining allowance at each "
            "budget level. Application-estimated, not provider-billed."
        ),
    )
    #: The approved flow this suite was generated against. A suite is only
    #: meaningful relative to one flow version, and the approved flow is not
    #: necessarily the current one, so the answer is recorded rather than
    #: left to be re-derived later.
    flow_version_id: UUID
    flow_version_no: int = Field(ge=1)


class TestSuiteEditRequest(ContractModel):
    """Body of `POST /projects/{project_id}/tests/versions` — a manual edit.

    The whole suite is submitted rather than a patch, so the edit can be
    validated as one artifact and nothing has to be inferred about intent. The
    submitted `TestSuite` *is* the candidate: it is accepted whole or refused
    whole, and no case is ever trimmed or rewritten on the reviewer's behalf.

    `base_version_no` is the version the reviewer was editing. If it is no
    longer current the edit is refused with 409 rather than silently
    overwriting another reviewer's work — the same optimistic-concurrency
    contract `app.flow.schemas.FlowEditRequest` carries.

    Validated against the **permissive** stored contract, not the generation
    one: a reviewer may legitimately end up with a QA-only suite mid-edit, and
    the per-screen minimum and quality gate are re-applied at approval rather
    than on every save. `app.testgen.review` documents that split.
    """

    __test__: ClassVar[bool] = False

    test_suite: TestSuite
    base_version_no: int = Field(
        ge=1, description="The version this edit was based on. Must still be current."
    )
    created_by: CreatedBy | None = Field(
        default=None, description="Actor recorded on the resulting test-suite version."
    )


class TestSuiteApprovalResponse(ContractModel):
    """Body of a successful `POST /projects/{project_id}/tests/approvals`.

    The counterpart of `app.flow.schemas.ApprovalResponse`, plus the flow the
    suite is pinned to: a verdict on a test suite is only meaningful relative
    to the flow its cases were written against, so the response says which one
    that was rather than leaving a reader to assume it is the current approval.
    """

    __test__: ClassVar[bool] = False

    approval: ApprovalRecordSummary
    test_suite_version: TestSuiteVersionSummary
    #: Null only when the artifact could not be linked to a flow version — a
    #: rejection may be recorded against a suite whose lineage is broken, which
    #: is precisely the kind of thing worth rejecting.
    flow_version_id: UUID | None = None
    flow_version_no: int | None = Field(default=None, ge=1)


class ApprovedTestSuiteDetail(TestSuiteVersionDetail):
    """The approved test suite, with the approval that pinned it.

    What the Excel exporter consumes. Distinct from the *current* version,
    which may have moved on through further edits or a regeneration — exporting
    the newest artifact rather than the signed-off one is exactly the mistake
    this contract exists to prevent.
    """

    __test__: ClassVar[bool] = False

    approval: ApprovalRecordSummary
    flow_version_id: UUID
    flow_version_no: int = Field(ge=1)
