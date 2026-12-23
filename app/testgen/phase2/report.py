"""What became of every canonical case, and which of them are exported.

The last two layers: the export artifact and the diagnostics. They are kept in
one module because they have to agree - a report that lists findings beside an
artifact nobody can tie back to it is how an exporter ends up shipping an empty
array while claiming to have converted a suite.

Three rules hold here:

* **every canonical case appears exactly once**, whatever became of it, with
  the signed-off case carried through. Conversion is additive: a case this
  runner cannot take is still a test, and a reader who sees "needs a locator"
  must be able to see the case that needs it.
* **the artifact is a function of readiness**, not of whether serialisation
  happened to succeed. `ExportTier.EXECUTION_READY` is the default and holds
  only cases whose steps *and* verification hold up; asking for
  `WITH_EXPLORATORY` adds cases that will run faithfully but verify nothing,
  and they stay labelled as such.
* **diagnostics never enter the artifact.** A runner payload carries only keys
  the runner reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.schemas.testing import QATestCase
from app.testgen.phase2.artifact import Phase2Case
from app.testgen.phase2.capabilities import RunnerProfile
from app.testgen.phase2.gate import GateResult, ReadinessStatus, assess_gate
from app.testgen.phase2.problems import REDACTED, SENSITIVE_VALUE, ConversionProblem
from app.testgen.phase2.readiness import Assessment, Readiness

__all__ = [
    "ASSUMPTIONS",
    "CaseOutcome",
    "ConversionReport",
    "ConversionStatus",
    "ExportTier",
    "canonical_of",
]

#: The choices the conversion makes that a reviewer of an artifact should be
#: able to see without reading this package. Runner-specific caveats are not
#: here - they come from the profile, and `to_dict` serves both.
ASSUMPTIONS: tuple[str, ...] = (
    (
        "Three questions are kept apart: whether a canonical case could be "
        "mapped (status), whether the mapping can verify the case's objective "
        "(readiness), and whether it is exported (export_tier). A case is "
        "never called converted because it serialised."
    ),
    (
        "The default artifact holds execution-ready cases only. Exploratory "
        "cases - faithful steps, nothing the runner can check - are exported "
        "only when asked for, and remain labelled."
    ),
    (
        "Targets are the accessible name and role the evidence recorded, "
        "rendered in the target runner's own locator syntax, or a CSS selector "
        "a source states literally. A control whose accessible name is only "
        "its own type carries no identity and resolves to nothing."
    ),
    (
        "A flow element's free-form `element_type` is normalised to a role "
        "through a fixed table, and only when the capture recorded no role for "
        "that control. A type outside the table resolves to nothing rather "
        "than to a guessed role."
    ),
    (
        "An assertion's text must be quoted in the canonical case: a runner "
        "matches it against page content, so a paraphrase would assert prose "
        "the application never renders."
    ),
    (
        "A location assertion is made only about a destination the evidence "
        "knows - a URL or path the case states, or an observed screen whose "
        "recorded URL really contains that screen's key."
    ),
    (
        "Multi-field test data written as 'Label: value, Label: value' becomes "
        "one entry step per field, and only when every field resolves to its "
        "own target and value. One unresolvable field leaves the whole step "
        "unconverted, because a form filled in part is a different test."
    ),
    (
        "A value that reads as a real secret is withheld from both artifact "
        "and report; a value the approved case supplies for a test account is "
        "exported as given, because it is the author's test data."
    ),
)


class ConversionStatus(StrEnum):
    """How much of a canonical case could be mapped onto this runner."""

    #: Every step and the expected result mapped.
    CONVERTED = "converted"
    #: Something mapped and something did not.
    PARTIAL = "partial"
    #: Nothing executable could be mapped.
    UNCONVERTIBLE = "unconvertible"


class ExportTier(StrEnum):
    """Which cases an export asks for.

    Additive and ordered: `WITH_EXPLORATORY` is `EXECUTION_READY` plus the
    exploratory cases. Nothing else is ever exported, so a new tier would have
    to state its own readiness rule here.
    """

    EXECUTION_READY = "execution_ready"
    WITH_EXPLORATORY = "with_exploratory"

    @property
    def readinesses(self) -> frozenset[Readiness]:
        if self is ExportTier.WITH_EXPLORATORY:
            return frozenset({Readiness.EXECUTION_READY, Readiness.EXPLORATORY})
        return frozenset({Readiness.EXECUTION_READY})


def canonical_of(case: QATestCase) -> dict[str, Any]:
    """The signed-off case, carried into the report as approved.

    **The whole case**, not a selection of it. The echo exists so a reader
    looking at "this needs a locator" can see the case that needs it, and a
    partial echo would be the same information loss this package was built to
    stop, one layer further on. So it is derived from the model - every
    canonical field, by name - rather than listed by hand, and a field added
    to the schema appears here without anyone remembering to add it.

    Two departures from a plain dump, both deliberate:

    * a step's `test_data` is replaced where it tripped the secret check,
      because this report is a file an operator downloads and forwards. The
      problem beside it says what was there.
    * `source_refs` is flattened to the segment ids, which is what a reader
      follows; the confidence and reason stay in the stored artifact.
    """
    echoed = case.model_dump(mode="json")
    echoed["source_refs"] = [ref.segment_id for ref in case.source_refs]
    for step in echoed["steps"]:
        value = step.get("test_data")
        if value is not None and SENSITIVE_VALUE.search(value):
            step["test_data"] = REDACTED
    return echoed


@dataclass(frozen=True)
class CaseOutcome:
    """One canonical case, what was made of it, and how ready that is."""

    test_id: str
    status: ConversionStatus
    assessment: Assessment
    case: Phase2Case | None = None
    problems: tuple[ConversionProblem, ...] = ()
    canonical: Mapping[str, Any] = field(default_factory=dict)
    #: What an operator must do before this case can run, and why. Derived
    #: from `assessment` and `problems` and adding nothing of its own, so the
    #: two can never disagree - see `app.testgen.phase2.gate`.
    gate: GateResult | None = None
    #: Which authentication shape this case is, which signal decided it, and
    #: what that signal was. Carried so a `NEEDS_AUTH` can be audited: the
    #: previous classifier gave no account of itself beyond the word it had
    #: matched, and a reviewer could not tell a declaration from a guess.
    #: `None` for an outcome built before the decision existed.
    authentication: Any = None

    @property
    def readiness(self) -> Readiness:
        return self.assessment.readiness

    @property
    def gate_status(self) -> ReadinessStatus:
        """The operator-facing status, assessed on demand when it was not supplied.

        Assessing here rather than requiring it at construction keeps every
        existing caller - and every test that builds an outcome directly -
        working, while making the status available wherever an outcome is.
        """
        if self.gate is not None:
            return self.gate.status
        return assess_gate(self.assessment, self.problems).status

    @property
    def export_tier(self) -> ExportTier | None:
        """The narrowest tier that exports this case, or `None` for never."""
        if self.case is None:
            return None
        if self.readiness is Readiness.EXECUTION_READY:
            return ExportTier.EXECUTION_READY
        if self.readiness is Readiness.EXPLORATORY:
            return ExportTier.WITH_EXPLORATORY
        return None

    def exported_in(self, tier: ExportTier) -> bool:
        return self.case is not None and self.readiness in tier.readinesses

    def dispatchable_in(self, tier: ExportTier) -> bool:
        """Whether this case may be sent to a browser in `tier`.

        **Export and dispatch are different questions.** An artifact a human
        downloads may legitimately contain a case that is not ready to run -
        that is how a reviewer sees what is missing. Dispatching one is how a
        signed-out run reports a locator failure against a page it was never
        going to reach.

        So this is `exported_in` *and* a gate status that does not block. Every
        execution path asks this rather than deciding for itself, which is what
        makes the gate a condition rather than a label.
        """
        return self.exported_in(tier) and not self.gate_status.blocks_dispatch

    @property
    def unresolved(self) -> tuple[ConversionProblem, ...]:
        """The gaps that remain even where the case can still run."""
        return tuple(problem for problem in self.problems if not problem.blocks_execution)

    def to_dict(self, tier: ExportTier) -> dict[str, Any]:
        return {
            "test_id": self.test_id,
            "status": self.status.value,
            "readiness": self.readiness.value,
            "execution_readiness": (
                self.gate.to_dict()
                if self.gate is not None
                else assess_gate(self.assessment, self.problems).to_dict()
            ),
            "export_tier": self.export_tier.value if self.export_tier else None,
            "exported": self.exported_in(tier),
            "canonical": dict(self.canonical),
            "runner_case": self.case.to_dict() if self.case else None,
            "evidence": _evidence_of(self.case),
            "readiness_criteria": self.assessment.to_dict()["criteria"],
            "unmet_criteria": self.assessment.to_dict()["unmet"],
            "unresolved_assertions": [problem.to_dict() for problem in self.unresolved],
            "problems": [problem.to_dict() for problem in self.problems],
        }


def _evidence_of(case: Phase2Case | None) -> dict[str, Any] | None:
    """Which segments support a converted case's url, steps and assertions.

    Beside the runner case rather than inside it: the payload must carry no
    non-contract keys, and a reviewer still has to be able to ask "what
    evidence says this URL is right".
    """
    if case is None:
        return None
    return {
        "url": list(case.url_source_refs),
        #: Which kind of answer the URL is. A case that starts on a configured
        #: target cites no segment, and a reader comparing deployments needs to
        #: be told that rather than left to infer it from an empty list.
        "url_origin": case.url_origin,
        "steps": [list(step.source_refs) for step in case.steps],
        "expected": [list(expectation.source_refs) for expectation in case.expected],
        #: **How each selector was written**, which the segment ids do not say.
        #: `role_name` and `dom_id` can rest on the same recording and are not
        #: equally durable, and a reviewer deciding whether to trust a case
        #: wants to know which it got. Empty where a part needs no target.
        "locator_strategy": {
            "steps": [step.strategy for step in case.steps],
            "expected": [expectation.strategy for expectation in case.expected],
        },
        #: **What kind of evidence each part rests on**, not just which
        #: segments carry it. `seg_004` says where to look; it does not say
        #: whether that segment is a recording of the application or a
        #: description of it, and the two are different warrants for the same
        #: selector. Reported per step and per assertion rather than per case
        #: so a reviewer can see *which* step is the inferred one.
        "modality": {
            "case": case.modality.value,
            "url": case.url_modality.value,
            "steps": [step.modality.value for step in case.steps],
            "expected": [expectation.modality.value for expectation in case.expected],
        },
    }


@dataclass(frozen=True)
class ConversionReport:
    """Every outcome, the artifact, and the two kept consistent."""

    outcomes: tuple[CaseOutcome, ...] = ()
    runner: RunnerProfile | None = None

    def selected(self, tier: ExportTier = ExportTier.EXECUTION_READY) -> tuple[Phase2Case, ...]:
        """The cases this tier exports, in suite order."""
        return tuple(
            outcome.case
            for outcome in self.outcomes
            if outcome.case is not None and outcome.exported_in(tier)
        )

    @property
    def cases(self) -> tuple[Phase2Case, ...]:
        """The default export: execution-ready cases only."""
        return self.selected()

    @property
    def exploratory_cases(self) -> tuple[Phase2Case, ...]:
        return tuple(
            outcome.case
            for outcome in self.outcomes
            if outcome.case is not None and outcome.readiness is Readiness.EXPLORATORY
        )

    @property
    def problems(self) -> tuple[ConversionProblem, ...]:
        return tuple(problem for outcome in self.outcomes for problem in outcome.problems)

    def artifact(self, tier: ExportTier = ExportTier.EXECUTION_READY) -> list[dict[str, Any]]:
        """The runner input: a bare JSON array, no diagnostics mixed in."""
        return [case.to_dict() for case in self.selected(tier)]

    def counts(self) -> dict[str, int]:
        counts = {status.value: 0 for status in ConversionStatus}
        for outcome in self.outcomes:
            counts[outcome.status.value] += 1
        return counts

    def gate_counts(self) -> dict[str, int]:
        """How many cases sit in each execution-readiness status.

        Every status is present even at zero, so a reader can tell "none need
        authentication" from "authentication was never assessed".
        """
        counts = {status.value: 0 for status in ReadinessStatus}
        for outcome in self.outcomes:
            counts[outcome.gate_status.value] += 1
        return counts

    def readiness_counts(self) -> dict[str, int]:
        counts = {readiness.value: 0 for readiness in Readiness}
        for outcome in self.outcomes:
            counts[outcome.readiness.value] += 1
        return counts

    def problem_kinds(self) -> dict[str, int]:
        kinds: dict[str, int] = {}
        for problem in self.problems:
            kinds[problem.kind.value] = kinds.get(problem.kind.value, 0) + 1
        return dict(sorted(kinds.items()))

    def blockers(self) -> dict[str, list[str]]:
        """Problem kind -> the cases it keeps out of every tier.

        What an operator acts on: one locator discovered, or one expected
        result quoted, can move several cases at once. A case that is merely
        exploratory is not blocked - it is exported on request - so it is not
        listed here.
        """
        grouped: dict[str, set[str]] = {}
        for outcome in self.outcomes:
            if outcome.export_tier is not None:
                continue
            for problem in outcome.problems:
                if problem.blocks_execution:
                    grouped.setdefault(problem.kind.value, set()).add(outcome.test_id)
        return {kind: sorted(ids) for kind, ids in sorted(grouped.items())}

    def responsible_stages(self) -> dict[str, list[str]]:
        """Earliest responsible stage -> the cases it keeps out of every tier.

        The grouping an operator plans from, which `blockers` cannot give them.
        Fifty-four cases reported `missing_locator` tells a reader to go
        looking for locators; the same fifty-four split into "the generator
        invented a target", "the reconstruction described a container" and "the
        source never recorded the control" tells three different people what to
        do, and two of those jobs are not locator hunts at all.

        Same population as `blockers`, cut a different way, so the two always
        total the same cases - asserted in
        `tests/test_testgen_phase2_diagnostics.py`.
        """
        grouped: dict[str, set[str]] = {}
        for outcome in self.outcomes:
            if outcome.export_tier is not None:
                continue
            for problem in outcome.problems:
                if problem.blocks_execution and problem.responsible_stage:
                    grouped.setdefault(problem.responsible_stage.value, set()).add(outcome.test_id)
        return {stage: sorted(ids) for stage, ids in sorted(grouped.items())}

    def limitations(self) -> dict[str, list[str]]:
        """Limitation category -> the cases it keeps out of every tier.

        The third cut, and the one that says whether the work is *possible*.
        `evidence_absent` needs a richer source; `capability_absent` needs code
        or a different runner; `environment_required` needs a fixture. A plan
        built on the kind alone cannot tell those apart.
        """
        grouped: dict[str, set[str]] = {}
        for outcome in self.outcomes:
            if outcome.export_tier is not None:
                continue
            for problem in outcome.problems:
                if problem.blocks_execution:
                    grouped.setdefault(problem.limitation.value, set()).add(outcome.test_id)
        return {name: sorted(ids) for name, ids in sorted(grouped.items())}

    def unmet_criteria(self) -> dict[str, list[str]]:
        """Readiness criterion -> the cases that do not meet it."""
        grouped: dict[str, set[str]] = {}
        for outcome in self.outcomes:
            for criterion in outcome.assessment.unmet:
                grouped.setdefault(criterion.name, set()).add(outcome.test_id)
        return {name: sorted(ids) for name, ids in sorted(grouped.items())}

    def to_dict(self, tier: ExportTier = ExportTier.EXECUTION_READY) -> dict[str, Any]:
        """The diagnostics response. The artifact is served separately."""
        return {
            "runner_contract": self.runner.contract_source if self.runner else "",
            "runner_capabilities": self.runner.describe() if self.runner else {},
            "assumptions": [
                *ASSUMPTIONS,
                *(self.runner.caveats if self.runner else ()),
            ],
            "export": {
                "tier": tier.value,
                "tiers": [member.value for member in ExportTier],
                "counts": {member.value: len(self.selected(member)) for member in ExportTier},
            },
            "summary": {
                "cases_total": len(self.outcomes),
                **self.counts(),
                "readiness": self.readiness_counts(),
                "exported": len(self.selected(tier)),
                "problem_kinds": self.problem_kinds(),
                "blockers": self.blockers(),
                #: The same blocked cases grouped by who owes the fix and by
                #: what sort of shortfall it is. Three cuts of one population,
                #: because "which kind of problem" is the question an operator
                #: asks last: they need to know whose job it is first.
                "responsible_stages": self.responsible_stages(),
                "limitations": self.limitations(),
                "unmet_criteria": self.unmet_criteria(),
            },
            "cases": [outcome.to_dict(tier) for outcome in self.outcomes],
        }
