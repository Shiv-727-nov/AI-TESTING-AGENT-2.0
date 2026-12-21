"""Why a conversion could not finish, in a form a reader can act on.

A problem is a *diagnosis*, and three things about it matter beyond its text:

* `kind` groups it, so a report can say "three cases need one locator";
* `path` addresses the part at fault the way the traceability and quality
  reports do, so a reader can find it in the stored suite;
* `blocks_execution` separates the two questions the report must keep apart. A
  step that did not resolve means the case cannot run as written. An outcome no
  runner assertion can express leaves a case that still runs and still does
  what it says, with a verification gap a human owes. Conflating them is what
  made an earlier version of this exporter report fifteen cases and ship none.

**`blocks_execution` is derived, and that is a hardening rather than a tidy-up.**
It used to be a constructor argument. A call site could therefore declare a
*step* problem non-blocking, and one did: an unaddressable inspection was marked
non-blocking on the reasoning that an inspection performs no action. The case
was then emitted with a canonical step that had produced no runner step - the
`canonical_steps_converted` figure rose, `ConversionStatus` improved, and
nothing new had been expressed. The change had to be withdrawn. Now the answer
comes from `part_of(path)`: the URL, the preconditions and the steps are what a
case needs to *run*; its assertions and its expected result are what it needs to
*verify*. A diagnostic cannot disagree with the conversion that produced it,
because it no longer gets a say.

**Three structured facts beyond the text**, so a report can group by them and a
test can assert them: `kind` (what went wrong), `responsible_stage` (the
*earliest* stage that could have prevented it) and `limitation` (what sort of
shortfall it is). The stage is the one a reader acts on - "the generator invented
this target" and "the reconstruction described a container" are different jobs
for different people - and the kind alone does not determine it, which is why
`DIAGNOSIS` lists the stages each kind may legitimately name rather than one.

The secret policy lives here too, because it is the one place where a value is
deliberately withheld rather than resolved.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "DIAGNOSIS",
    "EXECUTION_PARTS",
    "REDACTED",
    "SENSITIVE_VALUE",
    "CasePart",
    "ConversionProblem",
    "Diagnosis",
    "LimitationCategory",
    "ProblemKind",
    "ResponsibleStage",
    "part_of",
]


class ProblemKind(StrEnum):
    """Stable slugs, so a report can be grouped and compared across runs."""

    MISSING_URL = "missing_url"
    MISSING_LOCATOR = "missing_locator"
    AMBIGUOUS_LOCATOR = "ambiguous_locator"
    MISSING_VALUE = "missing_value"
    #: The step's verb could not be read as any canonical operation.
    UNSUPPORTED_ACTION = "unsupported_action"
    #: The verb names more than one operation and the case does not say which.
    #: Distinct from `UNSUPPORTED_ACTION`, which is a verb nothing could read:
    #: here the reading is the problem, and declaring a target, naming a value
    #: or stating the expected state would settle it.
    AMBIGUOUS_OPERATION = "ambiguous_operation"
    #: The target resolved, and its kind of control cannot carry the operation
    #: the step describes - filling a link, choosing from a button. Structurally
    #: expressible and semantically wrong, so it is reported rather than
    #: emitted.
    INCOMPATIBLE_TARGET = "incompatible_target"
    #: The operation was read, and *this runner* cannot perform it. A different
    #: runner might; the canonical case is unaffected either way.
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    UNMAPPABLE_EXPECTED_RESULT = "unmappable_expected_result"
    #: A *step* that only looks at something could not be expressed: it named
    #: no element this runner can address and quoted no text to find.
    #:
    #: **Distinct from `UNMAPPABLE_EXPECTED_RESULT`, and blocking like any
    #: other unresolved step.** The distinction is about *what* could not be
    #: expressed, not about how much it costs: that kind is the case's own
    #: expected result - the thing the case exists to check - while this is one
    #: mid-case look. A reader needs to know which, because the remedies
    #: differ: declare the control the step inspects, versus quote the outcome.
    #:
    #: **Non-blocking was tried and withdrawn.** The argument was that an
    #: inspection performs no action, so dropping it leaves the steps around it
    #: doing what the case said. It measured at *no* readiness gain on its own,
    #: and it broke the invariant
    #: `test_an_exported_case_performs_the_operations_its_canonical_case_described`
    #: pins - every canonical step becomes exactly one runner step - which is
    #: what stops a step being silently dropped, reordered or swapped. This
    #: module's own header states the rule it would have bent: "a step that did
    #: not resolve means the case cannot run as written".
    UNVERIFIABLE_INSPECTION = "unverifiable_inspection"
    SENSITIVE_TEST_DATA = "sensitive_test_data"
    NO_RESOLVED_STEPS = "no_resolved_steps"
    #: The case declares a precondition the runner cannot establish and the
    #: conversion cannot show is already true.
    UNSATISFIED_PREREQUISITE = "unsatisfied_prerequisite"


class CasePart(StrEnum):
    """Which part of a canonical case a problem is about.

    Read from the problem's `path`, which every call site already sets to
    address the part at fault the way the traceability and quality reports do.
    The point of naming it is the split below: these are the two things a case
    is made of, and only one of them has to work for the case to run.
    """

    URL = "url"
    PRECONDITIONS = "preconditions"
    STEPS = "steps"
    ASSERTIONS = "assertions"
    EXPECTED_RESULT = "expected_result"
    #: A path this module does not recognise. Treated as blocking, because an
    #: unrecognised fault is not a demonstrated non-fault.
    UNKNOWN = "unknown"


#: The parts a case needs in order to *run*. A problem with any of them means
#: the case cannot execute as written; a problem with the rest leaves a case
#: that runs and does what it says, with a verification gap a human owes.
#:
#: `UNKNOWN` is in here deliberately. A path shape nobody taught this module is
#: more likely a new way for a case to be unrunnable than a new way for it to be
#: unverifiable, and the safe answer to "we do not know" is "it does not run".
EXECUTION_PARTS: frozenset[CasePart] = frozenset(
    {CasePart.URL, CasePart.PRECONDITIONS, CasePart.STEPS, CasePart.UNKNOWN}
)


def part_of(path: str) -> CasePart:
    """Which part of the case `path` addresses.

    Paths are `url`, `steps`, `steps[2].test_data`, `assertions[0]`,
    `preconditions[1]`, `expected_result` - so the root segment decides, and a
    deeper path cannot change the answer. `steps[2].test_data` is a problem
    with a step however specifically it is addressed.
    """
    root = path.split("[", 1)[0].split(".", 1)[0].strip()
    try:
        return CasePart(root)
    except ValueError:
        return CasePart.UNKNOWN


class ResponsibleStage(StrEnum):
    """The **earliest** stage that could have prevented this problem.

    Earliest, not nearest, and the difference is the whole value of the field.
    A case pointed at an element the approved flow declares nowhere surfaces in
    the conversion, and the conversion could not have prevented it: the
    generator wrote a target no evidence supports. Reporting the conversion
    would send a reader to fix the wrong thing - which is what the prose
    diagnostics did, and why 54 ParcelPilot cases were all described as
    `missing_locator` when they had six different causes.
    """

    #: The source material does not contain the detail. No later stage can
    #: recover it; a capture, a fuller specification or an operator must supply
    #: it.
    INGESTION = "ingestion"
    #: The reconstruction described the application in a way that carries no
    #: executable detail - a container where the case means an item inside it,
    #: an element with no addressable kind.
    FLOW_RECONSTRUCTION = "flow_reconstruction"
    #: The approved flow is self-inconsistent or incomplete in a way a reviewer
    #: could have caught, such as two controls sharing one label.
    FLOW_REVIEW = "flow_review"
    #: The generated case says something the approved flow does not support: an
    #: invented target, a verb that reads as nothing, a step naming no object.
    TEST_GENERATION = "test_generation"
    #: This layer. The evidence and the case are both sound and the mapping
    #: between them is missing - a control vocabulary not in the table, a verb
    #: family not in the dictionary.
    CONVERSION = "conversion"
    #: The runner cannot do it. The canonical case is correct and a different
    #: runner, or a human, may perform it.
    RUNNER_CAPABILITY = "runner_capability"
    #: An operator has to supply configuration - a base URL, a target
    #: environment.
    EXECUTION_SETUP = "execution_setup"
    #: State nobody can arrange from a cold browser: seeded data, a prior
    #: account, a fixture.
    ENVIRONMENT = "environment"


class LimitationCategory(StrEnum):
    """What *sort* of shortfall it is, independently of who owes the fix.

    Orthogonal to `ResponsibleStage` on purpose: "the evidence does not contain
    it" and "the evidence contains two of it" are both the reconstruction's to
    answer and need different work, while "the evidence does not contain it"
    and "the runner cannot do it" need the same kind of work from different
    people.
    """

    #: The detail is not in the evidence at all.
    EVIDENCE_ABSENT = "evidence_absent"
    #: The evidence offers more than one answer and nothing chooses.
    EVIDENCE_AMBIGUOUS = "evidence_ambiguous"
    #: The evidence is there and nothing can express it: no mapping, no
    #: assertion, no action.
    CAPABILITY_ABSENT = "capability_absent"
    #: It could be expressed and the result would mean something else - filling
    #: a link, clicking a container.
    SEMANTIC_MISMATCH = "semantic_mismatch"
    #: Deliberately withheld. The value is available and policy refuses it.
    POLICY_WITHHELD = "policy_withheld"
    #: It needs state or configuration arranged outside the artifact.
    ENVIRONMENT_REQUIRED = "environment_required"


@dataclass(frozen=True)
class Diagnosis:
    """What a kind of problem may legitimately claim about itself.

    `stages` rather than one stage, because for several kinds the earliest
    responsible stage genuinely depends on the case. A target the flow declares
    on *another* screen is the generator's error; a target the flow declares on
    this screen in a kind nothing can address is the reconstruction's; a target
    whose spelling the role table has not been taught is this layer's. Same
    kind, three stages, and a reader needs the right one. What must not happen
    is a fourth answer nobody intended, so the set is closed and
    `ConversionProblem` checks membership.
    """

    limitation: LimitationCategory
    default_stage: ResponsibleStage
    stages: frozenset[ResponsibleStage] = field(default_factory=frozenset)

    def permits(self, stage: ResponsibleStage) -> bool:
        return stage is self.default_stage or stage in self.stages


#: One row per `ProblemKind`. `tests/test_testgen_phase2_diagnostics.py` asserts
#: the table is total, so a new kind cannot be added without deciding these.
DIAGNOSIS: Mapping[ProblemKind, Diagnosis] = {
    ProblemKind.MISSING_URL: Diagnosis(
        LimitationCategory.EVIDENCE_ABSENT,
        ResponsibleStage.INGESTION,
        frozenset({ResponsibleStage.EXECUTION_SETUP}),
    ),
    ProblemKind.MISSING_LOCATOR: Diagnosis(
        LimitationCategory.EVIDENCE_ABSENT,
        ResponsibleStage.INGESTION,
        frozenset(
            {
                # The flow declares the element on another screen: the case was
                # written against the wrong screen.
                ResponsibleStage.TEST_GENERATION,
                # The flow declares it here, in a kind no locator can address.
                ResponsibleStage.FLOW_RECONSTRUCTION,
                # The kind is addressable and the role table has not been
                # taught its spelling.
                ResponsibleStage.CONVERSION,
            }
        ),
    ),
    ProblemKind.AMBIGUOUS_LOCATOR: Diagnosis(
        LimitationCategory.EVIDENCE_AMBIGUOUS,
        ResponsibleStage.FLOW_REVIEW,
        frozenset({ResponsibleStage.TEST_GENERATION}),
    ),
    ProblemKind.MISSING_VALUE: Diagnosis(
        LimitationCategory.EVIDENCE_ABSENT,
        ResponsibleStage.TEST_GENERATION,
    ),
    ProblemKind.UNSUPPORTED_ACTION: Diagnosis(
        LimitationCategory.CAPABILITY_ABSENT,
        ResponsibleStage.TEST_GENERATION,
        frozenset({ResponsibleStage.CONVERSION}),
    ),
    ProblemKind.AMBIGUOUS_OPERATION: Diagnosis(
        LimitationCategory.EVIDENCE_AMBIGUOUS,
        ResponsibleStage.TEST_GENERATION,
    ),
    ProblemKind.INCOMPATIBLE_TARGET: Diagnosis(
        LimitationCategory.SEMANTIC_MISMATCH,
        ResponsibleStage.TEST_GENERATION,
        frozenset({ResponsibleStage.FLOW_RECONSTRUCTION}),
    ),
    ProblemKind.UNSUPPORTED_CAPABILITY: Diagnosis(
        LimitationCategory.CAPABILITY_ABSENT,
        ResponsibleStage.RUNNER_CAPABILITY,
    ),
    ProblemKind.UNMAPPABLE_EXPECTED_RESULT: Diagnosis(
        LimitationCategory.CAPABILITY_ABSENT,
        ResponsibleStage.TEST_GENERATION,
        frozenset({ResponsibleStage.RUNNER_CAPABILITY}),
    ),
    ProblemKind.UNVERIFIABLE_INSPECTION: Diagnosis(
        LimitationCategory.CAPABILITY_ABSENT,
        ResponsibleStage.TEST_GENERATION,
        frozenset({ResponsibleStage.FLOW_RECONSTRUCTION}),
    ),
    ProblemKind.SENSITIVE_TEST_DATA: Diagnosis(
        LimitationCategory.POLICY_WITHHELD,
        ResponsibleStage.TEST_GENERATION,
    ),
    ProblemKind.NO_RESOLVED_STEPS: Diagnosis(
        LimitationCategory.CAPABILITY_ABSENT,
        ResponsibleStage.TEST_GENERATION,
        frozenset({ResponsibleStage.FLOW_RECONSTRUCTION, ResponsibleStage.INGESTION}),
    ),
    ProblemKind.UNSATISFIED_PREREQUISITE: Diagnosis(
        LimitationCategory.ENVIRONMENT_REQUIRED,
        ResponsibleStage.ENVIRONMENT,
        frozenset({ResponsibleStage.TEST_GENERATION}),
    ),
}


#: A value that reads as a real secret rather than as test data. The check is
#: on the *value*, never on a label, and it looks for the shape of a
#: credential - a key, a token, a card or an account number - not for the word
#: "password", because an approved case's own `pw-fixture-1` is its author's
#: test data and withholding it would break a test that was fine.
SENSITIVE_VALUE = re.compile(
    r"\b(api[_-]?key|secret|bearer|access[_-]?token|refresh[_-]?token|"
    r"private[_-]?key|credential|cvv|card\s*number|ssn|otp)\b",
    re.IGNORECASE,
)

#: What replaces such a value where the report would otherwise echo it. The
#: canonical case keeps it - the review API serves the suite - but this report
#: is a file an operator downloads and forwards.
REDACTED = "[redacted: reported as a secret, see problems]"


@dataclass(frozen=True)
class ConversionProblem:
    """One reason a case or step could not be fully converted.

    Five questions answered, four of them machine-readable: what went wrong
    (`kind`), where (`path`, and `part` derived from it), who owes the fix
    (`responsible_stage`), what sort of shortfall it is (`limitation`), and
    whether the case can run at all (`blocks_execution`, derived).
    """

    test_id: str
    path: str
    kind: ProblemKind
    detail: str
    #: Which stage owes the fix, when the kind alone does not settle it. `None`
    #: takes the kind's default. A stage the kind does not permit is a bug in
    #: the caller, not a judgement call, so it is refused rather than recorded.
    responsible_stage: ResponsibleStage | None = None

    def __post_init__(self) -> None:
        diagnosis = DIAGNOSIS.get(self.kind)
        if diagnosis is None:  # pragma: no cover - the table is asserted total
            raise AssertionError(f"{self.kind} has no diagnosis")
        if self.responsible_stage is None:
            object.__setattr__(self, "responsible_stage", diagnosis.default_stage)
        elif not diagnosis.permits(self.responsible_stage):
            raise ValueError(
                f"{self.kind.value} cannot be attributed to "
                f"{self.responsible_stage.value}: a reader acts on this field, so "
                "the stages a kind may name are declared in `DIAGNOSIS` and "
                "adding one is a deliberate change there"
            )

    @property
    def part(self) -> CasePart:
        """Which part of the case is at fault, read from `path`."""
        return part_of(self.path)

    @property
    def limitation(self) -> LimitationCategory:
        """What sort of shortfall this is. A property of the kind alone."""
        return DIAGNOSIS[self.kind].limitation

    @property
    def blocks_execution(self) -> bool:
        """Whether the case cannot run as written.

        **Derived, never declared.** See this module's header: a call site that
        could answer this itself could - and did - report a step problem as
        non-blocking, which emitted a case with a canonical step that produced
        no runner step and moved the conversion statistic without expressing
        anything. The answer follows from which part of the case is at fault,
        so a diagnostic cannot disagree with the conversion that produced it.
        """
        return self.part in EXECUTION_PARTS

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_id": self.test_id,
            "path": self.path,
            "kind": self.kind.value,
            "detail": self.detail,
            "blocks_execution": self.blocks_execution,
            #: The structured half of the diagnosis. A report groups by these;
            #: `detail` is for the reader who has found their group.
            "case_part": self.part.value,
            "responsible_stage": (self.responsible_stage.value if self.responsible_stage else None),
            "limitation": self.limitation.value,
        }
