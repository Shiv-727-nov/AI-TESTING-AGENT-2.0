"""Closed value sets used by the contracts.

`SourceType` intentionally mirrors `app.models.enums.SourceType` instead of
importing it, which would pull in the ORM and the engine. A test asserts the
two stay identical.
"""

from enum import StrEnum


class SourceConfidence(StrEnum):
    EXPLICIT = "explicit"
    INFERRED = "inferred"


class SourceType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    CSV = "csv"
    TEXT = "text"
    MARKDOWN = "markdown"
    HTML = "html"
    TRANSCRIPT = "transcript"
    AUDIO = "audio"
    VIDEO = "video"


class QATestCategory(StrEnum):
    """What kind of testing a case is doing.

    The specification's section 4 names nineteen categories and section 9
    shows a case carrying several of them at once, so this is the vocabulary
    `QATestCase.test_type` lists from. The first five members are the original
    ones and keep their stored spellings: they *are* three of the
    specification's categories under this project's names - `validation` is
    input validation, `edge` is boundary value, `business_rule` is decision and
    business rule - and renaming them would rewrite every stored artifact for
    no gain.

    Members are added, never removed or re-spelled, so an older case always
    reads. `_missing_` accepts the specification's own capitalised labels, so
    "Input Validation" and "Boundary Value" validate onto the members that mean
    them.
    """

    # The original five. `validation`, `edge` and `business_rule` are the
    # specification's input-validation, boundary-value and decision categories.
    POSITIVE = "positive"
    NEGATIVE = "negative"
    EDGE = "edge"
    VALIDATION = "validation"
    BUSINESS_RULE = "business_rule"

    # The rest of section 4, in its order.
    FUNCTIONAL = "functional"
    STATE_TRANSITION = "state_transition"
    INTEGRATION = "integration"
    UI = "ui"
    API = "api"
    SECURITY = "security"
    ACCESSIBILITY = "accessibility"
    COMPATIBILITY = "compatibility"
    PERFORMANCE = "performance"
    RELIABILITY = "reliability"
    REGRESSION = "regression"
    DATA_INTEGRITY = "data_integrity"
    CONCURRENCY = "concurrency"
    EXPLORATORY = "exploratory"

    @classmethod
    def _missing_(cls, value: object) -> "QATestCategory | None":
        """Accept the specification's own labels for these categories.

        Section 9 writes them capitalised and spaced - "Input Validation",
        "Boundary Value", "Reliability and Recovery" - so those spellings are
        normalised onto the members that mean them rather than refused. The
        stored value is always the member's own.
        """
        if not isinstance(value, str):
            return None
        normalised = "_".join(value.strip().lower().replace("-", " ").split())
        synonyms = {
            "input_validation": cls.VALIDATION,
            "boundary": cls.EDGE,
            "boundary_value": cls.EDGE,
            "boundary_value_analysis": cls.EDGE,
            "decision": cls.BUSINESS_RULE,
            "decision_table": cls.BUSINESS_RULE,
            "business_rules": cls.BUSINESS_RULE,
            "decision_and_business_rule": cls.BUSINESS_RULE,
            "reliability_and_recovery": cls.RELIABILITY,
            "recovery": cls.RELIABILITY,
            "state": cls.STATE_TRANSITION,
        }
        if normalised in synonyms:
            return synonyms[normalised]
        for member in cls:
            if member.value == normalised:
                return member
        return None


class Priority(StrEnum):
    """How urgent a case is, stored in this project's own spelling.

    The canonical structure names these `P0`-`P3`, and the two scales are the
    same four levels in the same order, so those codes are accepted as input
    and map onto these members - see `_missing_`. The stored value stays
    `critical`/`high`/`medium`/`low` because every artifact ever written uses
    it and re-spelling them would rewrite history to no purpose; the mapping
    is the faithful one the task asks for rather than a second field.
    """

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    @classmethod
    def _missing_(cls, value: object) -> "Priority | None":
        """Accept the canonical `P0`-`P3` codes as input.

        Pydantic calls this when a value does not match a member, so
        `"P1"` validates to `HIGH` and round-trips as `"high"`. Case is
        ignored, because a generated case may write either.
        """
        if not isinstance(value, str):
            return None
        codes = {
            "p0": cls.CRITICAL,
            "p1": cls.HIGH,
            "p2": cls.MEDIUM,
            "p3": cls.LOW,
        }
        return codes.get(value.strip().lower())

    @property
    def code(self) -> str:
        """This level in the canonical `P0`-`P3` spelling."""
        return {
            Priority.CRITICAL: "P0",
            Priority.HIGH: "P1",
            Priority.MEDIUM: "P2",
            Priority.LOW: "P3",
        }[self]


class FailureClassification(StrEnum):
    """Why an executed case failed, from the specification's own list.

    A closed vocabulary because the distinction it draws is the point:
    section 15 requires that an automation or locator fault is not reported as
    a product defect, and a free string cannot be checked for that. Written
    only by something that watched a case run, so it is `null` everywhere in
    this system - see `QATestCase.failure_classification`.
    """

    PRODUCT_DEFECT = "PRODUCT_DEFECT"
    REQUIREMENT_MISMATCH = "REQUIREMENT_MISMATCH"
    TEST_DATA_ISSUE = "TEST_DATA_ISSUE"
    LOCATOR_ISSUE = "LOCATOR_ISSUE"
    AUTOMATION_SCRIPT_ISSUE = "AUTOMATION_SCRIPT_ISSUE"
    ENVIRONMENT_ISSUE = "ENVIRONMENT_ISSUE"
    DEPENDENCY_FAILURE = "DEPENDENCY_FAILURE"
    TIMING_ISSUE = "TIMING_ISSUE"
    PERMISSION_ISSUE = "PERMISSION_ISSUE"
    CONFIGURATION_ISSUE = "CONFIGURATION_ISSUE"
    INCONCLUSIVE = "INCONCLUSIVE"


class ExecutionStatus(StrEnum):
    """What is known about a case having been *run*.

    A separate question from every other verdict in this system, and the
    distinction is the reason this enum exists. A case can be structurally
    valid, fully converted for a runner, classified execution-ready and
    exported, and still have been run by nobody - so its status is `NOT_RUN`,
    and only something that watched it execute may say otherwise.

    The values are spelled in upper case, unlike the other enums here, because
    the canonical schema names them that way and a stored artifact has to carry
    the name the schema uses.
    """

    #: Where every case starts. The only value generation may produce: a model
    #: writing a test has not run it.
    NOT_RUN = "NOT_RUN"
    PASSED = "PASSED"
    FAILED = "FAILED"
    #: Could not be attempted - a prerequisite was not met.
    BLOCKED = "BLOCKED"
    #: Ran, and what happened does not answer the question.
    INCONCLUSIVE = "INCONCLUSIVE"
    #: The automation broke, which is not the application failing.
    AUTOMATION_ERROR = "AUTOMATION_ERROR"
    #: The environment broke, which is not the application failing either.
    ENVIRONMENT_ERROR = "ENVIRONMENT_ERROR"


class BehaviorSupport(StrEnum):
    """What kind of claim a QA case's expected result actually is.

    Section 4's four classes, as a field rather than as something a reader has
    to infer from citations. The distinction was previously unexpressible: a
    case asserting a deterministic outcome looked identical whether the source
    stated that outcome, whether it followed from something stated, or whether
    nobody knew - and a reviewer could only tell by reading every cited
    segment. `SourceRef.confidence` records how firmly a *citation* is held,
    which is a different question from how firmly the *expectation* is.

    Optional, and deliberately with no default. A stored artifact written
    before this field existed carries nothing here, and that is the honest
    reading - it was never asked, so inventing a value for it would be a claim
    this project did not make. Newly generated suites are required to state
    one - the generation gate in `app.testgen.quality` asks for it under
    `require_completeness` - so the absence cannot quietly become the normal
    case.
    """

    #: The source states this outcome. `explicit` is checkable: the case must
    #: cite at least one segment held `explicit`, or it is claiming more than
    #: its evidence carries.
    EXPLICIT = "explicit"
    #: A justified variation on stated behaviour - a boundary either side of a
    #: stated limit, an ordering the stated rule implies. No new product
    #: behaviour is invented; the outcome follows from something stated.
    DERIVED = "derived"
    #: The outcome is not known and the case exists to find out. Such a case may
    #: assert nothing, which is why `missing_assertions` exempts it.
    EXPLORATORY = "exploratory"
    #: A question a human must answer before any deterministic expectation can
    #: be written. Not a test result and not a defect - an open item.
    CLARIFICATION_REQUIRED = "clarification_required"


class Grounding(StrEnum):
    """Whether a developer case's implementation details were actually seen.

    No ingestion modality in this project is source code - pdf, docx, xlsx,
    csv, text, markdown, html, transcript, audio, video - so nothing a flow is
    reconstructed from can establish that a function exists, what it is called,
    or what it returns. Before this field, `UnitTestCase` *required*
    `component`, `function_under_test` and `framework`, which obliged every
    developer case to name symbols nothing could confirm: one real run produced
    `PricingEngine.calculateDisplayedPrice` with a `jest` framework against a
    flow reconstructed from a web walkthrough.

    Those three fields are now optional and this says which kind of case it is.
    The default is the safe one: a case that does not say has not inspected
    anything, so the symbols it names are targets to confirm rather than facts.
    """

    #: Implementation code was read, so the named symbols are facts. Only
    #: honest when the evidence could establish them, which in this project's
    #: current ingestion modalities it cannot - `app.testgen.quality` reports
    #: the claim rather than trusting it.
    INSPECTED = "inspected"
    #: Nothing was inspected. Any symbol named is a hypothesis for a developer
    #: to confirm, and the case is a discovery requirement rather than a
    #: runnable test. The default, because it is what is true of a case that
    #: never said.
    DISCOVERY_REQUIRED = "discovery_required"
