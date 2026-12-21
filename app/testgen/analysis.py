"""Duplicate, coverage and expansion analysis of a generated suite (M5.5).

The specification's sections 12, 13 and 16, as measurable results rather than
instructions in a prompt. Three pure functions of the artifacts a project
already holds — the suite, its approved flow, and the segments that flow
cites — so every number here can be recomputed from stored data and none of it
costs a provider call.

**What grounds each answer.** The specification is emphatic that coverage must
not be invented to be calculated, so each dimension below says where its
denominator comes from and refuses a percentage when it has none:

* the **approved flow** enumerates screens, elements, element validations,
  actions, navigation edges and rules. Those are real inventories a reviewer
  signed off, so they give real denominators.
* the **cited catalogue** enumerates the segments a suite may trace to, which
  is this project's stand-in for a requirements register.
* a **requirements register, role matrix, integration inventory, defect list
  or performance budget** is not in any of those, and nothing here pretends
  otherwise: those dimensions are reported as blocked, with what a source
  would have to carry.

**What this module never does.** It removes no case, merges no case, and calls
no provider. Section 12 asks for duplicate *candidates* and a count of what
was removed; nothing in this pipeline removes a case, so that count is zero and
says so. Section 16 asks for expansion where it is justified; `expansion_plan`
names the conditions that would justify it and stops there, because generating
them is a separate, paid operation and an analysis pass is not the place to
start one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from itertools import combinations
from typing import Any

from app.schemas.enums import QATestCategory
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import QATestCase, TestSuite

__all__ = [
    "PROBING_CATEGORIES",
    "BehaviourCoverageReport",
    "CoverageDimension",
    "CoverageReport",
    "DeclaredBehaviour",
    "DuplicateCandidate",
    "DuplicateReport",
    "ExpansionPlan",
    "ExpansionTarget",
    "Similarity",
    "StopReason",
    "behaviour_coverage",
    "coverage_report",
    "duplicate_report",
    "expansion_plan",
]


def _normalise(text: str) -> str:
    """Lowercased and whitespace-collapsed, for comparing two statements."""
    return " ".join(text.strip().lower().split()).rstrip(".")


#: A literal a case quoted. The only reference in an outcome or an assertion
#: specific enough to name a control: an outcome that merely contains a word
#: has not named anything, which is the substring match this module refuses to
#: make. Curly quotes included because a generated case often uses them.
_QUOTED = re.compile(r"[\"\'\u2018\u201c]([^\"\'\u2019\u201d]{2,200})[\"\'\u2019\u201d]")


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"\w+", text.lower()) if len(word) >= 3}


# --- section 12: duplicate analysis -------------------------------------------


class Similarity(StrEnum):
    """How alike two cases are, on the dimensions section 12 lists."""

    #: The same test twice: same place, same steps, same data, same outcome,
    #: and nothing that distinguishes them. Provable from the artifact.
    DUPLICATE = "duplicate"
    #: The same steps in the same place, but something they claim differs - a
    #: different outcome, requirement, risk or precondition. Section 12 calls
    #: these validly distinct, so they are reported and never removed.
    UNCERTAIN = "uncertain"


#: The dimensions two cases are compared on, in the specification's order.
#: Each maps to a reader on `QATestCase`; a dimension both cases leave empty
#: is "equal" and tells a reader nothing, which is why `distinguishing` only
#: counts the ones that actually differ.
_DIMENSIONS: tuple[str, ...] = (
    "objective",
    "requirement_reference",
    "preconditions",
    "inputs",
    "application_state",
    "steps",
    "expected_outcomes",
    "risk",
    "test_type",
)


def _dimension_value(case: QATestCase, dimension: str) -> Any:
    """One case's value on one comparison dimension, normalised."""
    if dimension == "objective":
        return _normalise(case.objective or case.title)
    if dimension == "requirement_reference":
        return _normalise(case.requirement_reference or "")
    if dimension == "preconditions":
        return tuple(sorted(_normalise(line) for line in case.preconditions))
    if dimension == "inputs":
        return tuple(step.test_data for step in case.steps)
    if dimension == "application_state":
        # Where the case runs. The state its preconditions establish is its own
        # dimension: counting preconditions here as well would make a pair that
        # differs only in its setup look like two unrelated tests, when it is
        # exactly the near-duplicate a reviewer should see.
        return case.screen_id
    if dimension == "steps":
        return tuple(
            (_normalise(step.action), _normalise(step.target or "")) for step in case.steps
        )
    if dimension == "expected_outcomes":
        return tuple(sorted(_normalise(line) for line in case.expected_results))
    if dimension == "risk":
        if case.risk is None:
            return ""
        return _normalise(f"{case.risk.impact} {case.risk.likelihood}")
    if dimension == "test_type":
        return tuple(sorted(member.value for member in case.test_type))
    raise AssertionError(dimension)  # pragma: no cover - the table is closed


@dataclass(frozen=True)
class DuplicateCandidate:
    """Two cases that may be the same test, and what they share."""

    left: str
    right: str
    similarity: Similarity
    shared: tuple[str, ...]
    differing: tuple[str, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": self.left,
            "right": self.right,
            "similarity": self.similarity.value,
            "shared": list(self.shared),
            "differing": list(self.differing),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DuplicateReport:
    """Every candidate pair, and an honest account of what became of them."""

    compared: int = 0
    candidates: tuple[DuplicateCandidate, ...] = ()

    @property
    def duplicates(self) -> tuple[DuplicateCandidate, ...]:
        return tuple(c for c in self.candidates if c.similarity is Similarity.DUPLICATE)

    @property
    def uncertain(self) -> tuple[DuplicateCandidate, ...]:
        return tuple(c for c in self.candidates if c.similarity is Similarity.UNCERTAIN)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs_compared": self.compared,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "duplicate_candidates": len(self.duplicates),
            "uncertain_candidates": len(self.uncertain),
            # Section 12 asks for the number removed or merged. Nothing in this
            # pipeline removes or merges a case: the suite a reviewer approves
            # is the suite that was generated, and merging two cases is a
            # judgement that can weaken failure diagnosis. So the honest
            # numbers are zero, with the policy stated rather than implied.
            "removed": 0,
            "merged": 0,
            "policy": (
                "Candidates are reported, never removed. A duplicate pair is "
                "refused at generation by the quality gate so the suite never "
                "stores one; an uncertain pair is for a reviewer to judge, "
                "because merging cases that differ in outcome, requirement or "
                "risk would weaken independent verification."
            ),
        }


def duplicate_report(suite: TestSuite) -> DuplicateReport:
    """Compare every pair of QA cases on section 12's dimensions.

    Deterministic and order-independent: each pair is compared once, in suite
    order, and the verdict depends only on the two cases.

    A pair is a **duplicate** when it runs in the same place with the same
    steps, the same inputs and the same outcomes, and nothing else
    distinguishes it. It is **uncertain** when all of those match and only its
    *description* differs - a different objective, requirement, risk, category
    or precondition - which section 12 says may be validly distinct, so it is
    surfaced rather than resolved.

    A pair whose **outcomes** differ is not reported at all, and that is the
    rule that makes the finding usable: two cases may share terse step wording
    and check entirely different things, and section 12 names a differing
    expected result as valid distinctness. A report that lists every such pair
    is a report nobody reads.
    """
    candidates: list[DuplicateCandidate] = []
    pairs = list(combinations(suite.qa, 2))

    for left, right in pairs:
        shared = tuple(
            dimension
            for dimension in _DIMENSIONS
            if _dimension_value(left, dimension) == _dimension_value(right, dimension)
        )
        differing = tuple(dimension for dimension in _DIMENSIONS if dimension not in shared)

        # The same steps, the same data, the same place **and** the same
        # claim. Dropping the claim from this set was tried and was wrong: a
        # suite whose steps are terse has several cases that share them and
        # check different outcomes, and §12 lists a differing expected result
        # as valid distinctness - so flagging those pairs buried the finding
        # that matters under ones that do not.
        same_test = {
            "steps",
            "inputs",
            "application_state",
            "expected_outcomes",
        } <= set(shared)
        if not same_test:
            continue

        if not differing:
            candidates.append(
                DuplicateCandidate(
                    left=left.test_id,
                    right=right.test_id,
                    similarity=Similarity.DUPLICATE,
                    shared=shared,
                    differing=(),
                    detail=(
                        "the same steps, inputs, place and outcomes, with nothing "
                        "to tell the two cases apart - one of them tests nothing "
                        "the other does not"
                    ),
                )
            )
            continue

        candidates.append(
            DuplicateCandidate(
                left=left.test_id,
                right=right.test_id,
                similarity=Similarity.UNCERTAIN,
                shared=shared,
                differing=differing,
                detail=(
                    "the same steps, inputs, place and outcomes, differing only "
                    f"in {', '.join(differing)}. Section 12 treats that as "
                    "possibly distinct: a reviewer decides, and neither case is "
                    "removed here"
                ),
            )
        )

    return DuplicateReport(compared=len(pairs), candidates=tuple(candidates))


# --- section 13: coverage analysis --------------------------------------------


@dataclass(frozen=True)
class CoverageDimension:
    """One coverage dimension, and what is known about it.

    `denominator_known` is the field that keeps this honest. A dimension whose
    inventory nothing in the inputs enumerates has no denominator, so it
    reports no percentage and says what a source would have to carry.
    """

    name: str
    kind: str
    denominator_known: bool
    note: str
    identified: tuple[str, ...] = ()
    covered: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: Conditions the evidence does not settle, each with the reason - a
    #: target that matches several controls, or a citation that names no
    #: particular one. Section 13 asks for these separately from "uncovered",
    #: because "nobody tested this" and "we cannot tell" are different answers
    #: and only the second is a question for whoever wrote the case.
    unresolved: Mapping[str, str] = field(default_factory=dict)
    #: Condition -> the cases whose **citations** name it without showing that
    #: they exercise it. Evidence traceability, which is a different claim from
    #: coverage and is kept separate from it: a case citing a screen
    #: observation that lists twenty controls is traceable to all twenty and
    #: tests none of them by that fact alone. The link is preserved because it
    #: is true and a reader following provenance needs it.
    evidence_linked: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    blocked: tuple[str, ...] = ()
    manual: tuple[str, ...] = ()

    @property
    def uncovered(self) -> tuple[str, ...]:
        return tuple(condition for condition in self.identified if not self.covered.get(condition))

    @property
    def percentage(self) -> float | None:
        """Covered share, or `None` when the denominator is not established."""
        if not self.denominator_known or not self.identified:
            return None
        covered = sum(1 for condition in self.identified if self.covered.get(condition))
        return round(100 * covered / len(self.identified), 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.name,
            "coverage_kind": self.kind,
            "denominator_known": self.denominator_known,
            "identified": list(self.identified),
            "identified_count": len(self.identified),
            "covered": {
                condition: list(tests) for condition, tests in sorted(self.covered.items()) if tests
            },
            "covered_count": sum(1 for c in self.identified if self.covered.get(c)),
            "uncovered": list(self.uncovered),
            "unresolved": dict(sorted(self.unresolved.items())),
            "evidence_linked": {
                condition: list(tests)
                for condition, tests in sorted(self.evidence_linked.items())
                if tests
            },
            "evidence_linked_count": sum(1 for tests in self.evidence_linked.values() if tests),
            "blocked": list(self.blocked),
            "manual": list(self.manual),
            "percentage": self.percentage,
            "note": self.note,
        }


@dataclass(frozen=True)
class CoverageReport:
    """Every dimension, and the three kinds of coverage kept apart."""

    dimensions: tuple[CoverageDimension, ...] = ()

    def by_name(self, name: str) -> CoverageDimension:
        return next(dimension for dimension in self.dimensions if dimension.name == name)

    @property
    def grounded(self) -> tuple[CoverageDimension, ...]:
        return tuple(d for d in self.dimensions if d.denominator_known)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimensions": [dimension.to_dict() for dimension in self.dimensions],
            "summary": {
                # Requirement coverage: what the approved artifacts enumerate.
                "requirement_coverage": {
                    dimension.name: dimension.percentage
                    for dimension in self.grounded
                    if dimension.kind == "requirement"
                },
                # Design coverage is a distribution, not a fraction: which
                # categories and levels the suite exercises. Nothing
                # establishes which ones *should* apply, so no percentage.
                "design_coverage": {
                    dimension.name: list(dimension.identified)
                    for dimension in self.dimensions
                    if dimension.kind == "design"
                },
                # Execution coverage is zero until something runs the suite,
                # and saying so is the point of keeping it separate.
                "execution_coverage": {
                    "executed": 0,
                    "note": (
                        "no case in this project has been executed; execution "
                        "coverage is not requirement coverage and neither is "
                        "code coverage, which nothing here measures"
                    ),
                },
                "blocked_dimensions": [
                    dimension.name
                    for dimension in self.dimensions
                    if not dimension.denominator_known
                ],
            },
        }


#: Dimensions section 13 asks for that nothing in a flow or a segment
#: catalogue enumerates. Reported as blocked with what would ground them,
#: because a percentage over an invented denominator is worse than no number.
_UNGROUNDED: tuple[tuple[str, str], ...] = (
    (
        "requirement_register",
        (
            "no requirements register is part of this project's inputs: a case "
            "traces to source segments, not to requirement IDs. A source that "
            "enumerates requirements would ground this dimension."
        ),
    ),
    (
        "user_roles",
        (
            "the approved flow models screens and controls, not actors. A role "
            "matrix would ground this."
        ),
    ),
    (
        "permissions",
        ("no permission model is enumerated by the flow or the cited segments."),
    ),
    (
        "integration_points",
        (
            "the flow describes one application's screens; an integration "
            "inventory or API contract would ground this."
        ),
    ),
    (
        "security_risks",
        ("no threat model or security requirement is enumerated in the inputs."),
    ),
    (
        "non_functional_requirements",
        (
            "no performance, availability or capacity objective is enumerated; a "
            "budget or SLO would ground this."
        ),
    ),
    (
        "known_defects",
        (
            "no defect list is part of the inputs, so regression against known "
            "defects cannot be measured here."
        ),
    ),
)


def _element_dimension(
    suite: TestSuite,
    flow: Flow,
    segments: Sequence[SourceSegment],
    identified: tuple[str, ...],
) -> CoverageDimension:
    """Which controls the suite **exercises**, and which it merely cites.

    Two different claims, kept apart because conflating them overstates what a
    suite tests:

    **Covered** - the case's own steps or assertions act on or verify this
    control, and the association is unambiguous. Three ways, all scoped to the
    screen the case runs on so that one label on two screens stays two
    controls:

    1. a step declares `target`, and it resolves to exactly one element of
       that screen. The step acts on it.
    2. an outcome or an assertion names it as a quoted literal, and the label
       is unique on that screen. The case verifies it.
    3. the case cites a segment this element also cites, and that segment names
       **this control and no other** of the screen's elements - an action
       observation, typically, which records an interaction with one control.
       That is evidence specific enough to say what the case is about.

    **Evidence-linked** - the case cites a segment that names this control
    along with others: a screen observation listing every control on the page.
    The citation is true provenance and is reported as such, but one citation
    of a twenty-control observation does not test twenty controls, so it is not
    coverage.

    What is *not* a route: a label appearing in a step's prose. "Enter the
    email address" would credit an element labelled `Address`.

    Three further distinctions this function does not blur. Coverage is not
    locatability: a declared target stays logical until
    `app.testgen.phase2.evidence` finds it, and a control exercised by a
    manual-only case is covered whether or not any runner could drive it.
    Coverage is not execution: nothing here has been run. And the denominator
    is every element the flow declares, whatever any of this concludes.
    """
    text_by_id = {segment.segment_id: segment.text for segment in segments}
    cases_by_screen: dict[str, list[Any]] = {}
    for case in suite.qa:
        cases_by_screen.setdefault(case.screen_id, []).append(case)

    covered: dict[str, set[str]] = {key: set() for key in identified}
    linked: dict[str, set[str]] = {key: set() for key in identified}
    unresolved: dict[str, str] = {}
    blocked: list[str] = []

    cited_by: dict[str, set[str]] = {}
    for case in suite.qa:
        for ref in case.source_refs:
            cited_by.setdefault(ref.segment_id, set()).add(case.test_id)

    for screen in flow.screens:
        by_label: dict[str, list[str]] = {}
        keys: dict[str, Any] = {}
        for element in screen.elements:
            key = f"{screen.screen_id}/{element.element_id}"
            keys[key] = element
            by_label.setdefault(_normalise(element.label), []).append(key)

        def named_in(text: str, labels: dict[str, list[str]] = by_label) -> set[str]:
            """Which of this screen's labels a piece of evidence names.

            A label contained in a longer matched one is dropped: evidence
            reading `the user fills in the "Contact Email:" textbox` names one
            control, and counting `Contact` as a second would make specific
            evidence look like a screen-wide listing - which is the difference
            between coverage and a provenance link.
            """
            lowered = _normalise(text)
            matched = {label for label in labels if label and label in lowered}
            return {
                label
                for label in matched
                if not any(other != label and label in other for other in matched)
            }

        for case in cases_by_screen.get(screen.screen_id, []):
            # 1. A declared target, resolved on this screen.
            for position, step in enumerate(case.steps, start=1):
                if step.target is None:
                    continue
                candidates = by_label.get(_normalise(step.target), [])
                if len(candidates) == 1:
                    covered[candidates[0]].add(case.test_id)
                elif candidates:
                    for candidate in candidates:
                        unresolved[candidate] = (
                            f"{case.test_id} step {position} targets "
                            f"{step.target!r}, which names "
                            f"{len(candidates)} controls on {screen.screen_id} "
                            "- the evidence does not say which, so neither does "
                            "this"
                        )
                else:
                    blocked.append(
                        f"{case.test_id} step {position} targets {step.target!r}, "
                        f"which names no element the flow declares on "
                        f"{screen.screen_id}: a logical target still needing one"
                    )

            # 2. A quoted reference in what the case claims. Quoted, because an
            #    outcome that merely mentions a word has not named a control.
            claimed = [*case.expected_results, *(a.assertion for a in case.assertions)]
            for statement in claimed:
                for literal in _QUOTED.findall(statement):
                    candidates = by_label.get(_normalise(literal), [])
                    if len(candidates) == 1:
                        covered[candidates[0]].add(case.test_id)

        # 3. Citations, split by how specific the cited evidence is.
        for key, element in keys.items():
            label = _normalise(element.label)
            if len(by_label.get(label, [])) != 1:
                unresolved.setdefault(
                    key,
                    (
                        f"{label!r} names more than one control on "
                        f"{screen.screen_id}, so a citation that mentions it "
                        "identifies neither; a declared target would"
                    ),
                )
                continue
            for ref in element.source_refs:
                text = text_by_id.get(ref.segment_id, "")
                mentioned = named_in(text)
                if label not in mentioned:
                    continue
                citing = cited_by.get(ref.segment_id, set())
                if len(mentioned) == 1:
                    # Evidence about this control and nothing else on the
                    # screen: specific enough to say the case is about it.
                    covered[key] |= citing
                else:
                    # A screen observation listing several controls. True
                    # provenance, no claim about what was exercised.
                    linked[key] |= citing

    for key in list(unresolved):
        if covered.get(key):
            del unresolved[key]
    for key, tests in linked.items():
        # A link is only worth reporting while it is the whole story.
        if covered.get(key):
            linked[key] = set()
        else:
            linked[key] = tests

    return CoverageDimension(
        name="flow_elements",
        kind="requirement",
        denominator_known=True,
        note=(
            "every control the approved flow declares. **Covered** means the "
            "case's steps or assertions exercise or verify it: a declared "
            "target resolving to one control on its own screen, a quoted "
            "reference in an outcome or assertion, or a citation specific "
            "enough to name that control and no other on the screen. "
            "**Evidence-linked** means the case cites evidence naming it among "
            "others - a screen observation listing many controls - which is "
            "provenance and not coverage. A label in step prose is neither, "
            "and covering a control is not the same as being able to locate it"
        ),
        identified=identified,
        covered={key: tuple(sorted(tests)) for key, tests in covered.items()},
        evidence_linked={key: tuple(sorted(tests)) for key, tests in linked.items()},
        unresolved=unresolved,
        blocked=tuple(blocked),
    )


def coverage_report(
    suite: TestSuite, flow: Flow, segments: Sequence[SourceSegment]
) -> CoverageReport:
    """Coverage of the suite against what the approved artifacts enumerate.

    Every grounded dimension's denominator is an inventory a reviewer signed
    off or an ingestion wrote; every ungrounded one says what it would need.
    Coverage is established two ways, both deterministic:

    * **by reference** - a case covers a screen when its `screen_id` names it,
      and an element when a step's target or wording names that element.
    * **by citation** - a case covers a rule, a validation, an action or a
      navigation edge when the case cites a segment that part of the flow
      cites. Citation is this project's traceability contract, so it is the
      honest test of whether a case was written about that thing.
    """
    cited: dict[str, set[str]] = {}
    for case in suite.qa:
        for ref in case.source_refs:
            cited.setdefault(ref.segment_id, set()).add(case.test_id)

    def covering(refs: Iterable[Any]) -> tuple[str, ...]:
        tests: set[str] = set()
        for ref in refs:
            tests |= cited.get(getattr(ref, "segment_id", str(ref)), set())
        return tuple(sorted(tests))

    dimensions: list[CoverageDimension] = []

    # 1. Screens: the one inventory every QA case is required to reference.
    screens = tuple(screen.screen_id for screen in flow.screens)
    dimensions.append(
        CoverageDimension(
            name="flow_screens",
            kind="requirement",
            denominator_known=True,
            note="every screen the approved flow declares; a case covers the one it starts on",
            identified=screens,
            covered={
                screen_id: tuple(
                    sorted(case.test_id for case in suite.qa if case.screen_id == screen_id)
                )
                for screen_id in screens
            },
        )
    )

    # 2. Elements, and 3. their validations - the input classes and boundaries
    #    the source actually establishes.
    elements = tuple(
        f"{screen.screen_id}/{element.element_id}"
        for screen in flow.screens
        for element in screen.elements
    )
    validations: list[str] = []
    validation_cover: dict[str, tuple[str, ...]] = {}
    for screen in flow.screens:
        for element in screen.elements:
            key = f"{screen.screen_id}/{element.element_id}"
            for index, validation in enumerate(element.validations):
                condition = f"{key}#{validation.kind or f'rule{index}'}"
                validations.append(condition)
                validation_cover[condition] = covering(validation.source_refs)
    dimensions.append(_element_dimension(suite, flow, segments, elements))
    dimensions.append(
        CoverageDimension(
            name="input_validations",
            kind="requirement",
            denominator_known=True,
            note=(
                "the validation rules the flow records per element - this "
                "project's inventory of input classes and boundaries. An empty "
                "inventory means the source stated none, not that none apply"
            ),
            identified=tuple(validations),
            covered=validation_cover,
        )
    )

    # 4. Actions and 5. navigation edges: behaviour and state transitions.
    actions = tuple(
        f"{screen.screen_id}/{action.action_id}"
        for screen in flow.screens
        for action in screen.actions
    )
    dimensions.append(
        CoverageDimension(
            name="flow_actions",
            kind="requirement",
            denominator_known=True,
            note="every action the flow records; covered by citation",
            identified=actions,
            covered={
                f"{screen.screen_id}/{action.action_id}": covering(action.source_refs)
                for screen in flow.screens
                for action in screen.actions
            },
        )
    )
    edges = tuple(f"{edge.from_screen_id}->{edge.to_screen_id}" for edge in flow.navigation)
    edge_cover: dict[str, tuple[str, ...]] = {}
    for edge in flow.navigation:
        key = f"{edge.from_screen_id}->{edge.to_screen_id}"
        by_citation = set(covering(edge.source_refs))
        by_outcome = {
            case.test_id
            for case in suite.qa
            if any(
                _normalise(edge.to_screen_id) in _normalise(outcome)
                for outcome in case.expected_results
            )
        }
        edge_cover[key] = tuple(sorted(by_citation | by_outcome))
    dimensions.append(
        CoverageDimension(
            name="state_transitions",
            kind="requirement",
            denominator_known=True,
            note=(
                "the navigation edges the flow records - the state transitions "
                "this source establishes. Covered by citation, or by an "
                "expected result naming the destination"
            ),
            identified=edges,
            covered=edge_cover,
        )
    )

    # 6. Rules: the business rules the flow carries, screen-scoped and global.
    rules = tuple(rule.rule_id for rule in flow.rules) + tuple(
        rule.rule_id for screen in flow.screens for rule in screen.rules
    )
    rule_refs = {rule.rule_id: rule.source_refs for rule in flow.rules}
    rule_refs.update(
        {rule.rule_id: rule.source_refs for screen in flow.screens for rule in screen.rules}
    )
    dimensions.append(
        CoverageDimension(
            name="business_rules",
            kind="requirement",
            denominator_known=True,
            note="every rule the approved flow declares; covered by citation",
            identified=rules,
            covered={rule_id: covering(refs) for rule_id, refs in rule_refs.items()},
        )
    )

    # 7. The cited catalogue: this project's stand-in for a requirements
    #    register, and the only inventory that covers the whole source.
    catalogue = tuple(segment.segment_id for segment in segments)
    dimensions.append(
        CoverageDimension(
            name="source_segments",
            kind="requirement",
            denominator_known=True,
            note=(
                "the segments the approved flow cites, which is what a case may "
                "trace to. Not a requirements register: a segment is evidence, "
                "and one requirement may span several"
            ),
            identified=catalogue,
            covered={
                segment_id: tuple(sorted(cited.get(segment_id, ()))) for segment_id in catalogue
            },
        )
    )

    # 8 and 9. Design distributions: what the suite exercises. No denominator,
    #    because nothing establishes which categories or levels *should* apply.
    dimensions.append(
        CoverageDimension(
            name="testing_categories",
            kind="design",
            denominator_known=False,
            note=(
                "the categories the suite claims. Which categories a scenario "
                "*requires* is a judgement the inputs do not settle, so this is "
                "a distribution and not a fraction"
            ),
            identified=tuple(
                sorted({member.value for case in suite.qa for member in case.test_type})
            ),
            covered={
                member: tuple(
                    sorted(
                        case.test_id
                        for case in suite.qa
                        if member in [m.value for m in case.test_type]
                    )
                )
                for member in sorted({m.value for case in suite.qa for m in case.test_type})
            },
        )
    )
    dimensions.append(
        CoverageDimension(
            name="test_levels",
            kind="design",
            denominator_known=False,
            note="the levels the suite declares; a case may leave it unstated",
            identified=tuple(sorted({case.test_level for case in suite.qa if case.test_level})),
            covered={
                level: tuple(sorted(case.test_id for case in suite.qa if case.test_level == level))
                for level in sorted({c.test_level for c in suite.qa if c.test_level})
            },
        )
    )

    # 10. Everything section 13 asks for that nothing here enumerates.
    for name, note in _UNGROUNDED:
        dimensions.append(
            CoverageDimension(
                name=name,
                kind="requirement",
                denominator_known=False,
                note=note,
                blocked=(f"no inventory in the inputs: {name}",),
            )
        )

    return CoverageReport(dimensions=tuple(dimensions))


# --- section 16: controlled expansion -----------------------------------------


class StopReason(StrEnum):
    """Why expansion stops. Never "enough cases were generated"."""

    #: Every grounded dimension is fully covered.
    OBJECTIVES_MET = "objectives_met"
    #: Gaps remain and are listed, so a human can decide to spend a call.
    GAPS_DOCUMENTED = "gaps_documented"
    #: The remaining dimensions have no inventory to expand against.
    BLOCKED_BY_EVIDENCE = "blocked_by_evidence"


@dataclass(frozen=True)
class ExpansionTarget:
    """One uncovered condition worth a case, and why it is worth one."""

    dimension: str
    condition: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "dimension": self.dimension,
            "condition": self.condition,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExpansionPlan:
    """What a further generation pass should cover, and what it would cost.

    A plan, not an action. Section 16 forbids a fixed case count as the
    completion criterion and this honours that by deriving every target from an
    uncovered condition in a grounded inventory - but it deliberately makes no
    provider call: expanding a suite is a paid generation, bounded by the
    project's own call budget, and an analysis endpoint is not the place to
    start one.
    """

    targets: tuple[ExpansionTarget, ...] = ()
    stop_reason: StopReason = StopReason.OBJECTIVES_MET
    duplicate_candidates: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": [target.to_dict() for target in self.targets],
            "target_count": len(self.targets),
            "stop_reason": self.stop_reason.value,
            "duplicate_candidates_outstanding": self.duplicate_candidates,
            "cost": (
                "Acting on this plan is a separate generation request against "
                "the project's existing provider-call budget. Nothing in this "
                "analysis calls a provider, and no expansion happens "
                "automatically."
            ),
            "completion_criteria": (
                "Expansion stops when every grounded dimension is covered, or "
                "the remaining gaps are documented, or the remaining "
                "dimensions have no inventory to expand against - never at a "
                "fixed number of cases."
            ),
        }


def expansion_plan(coverage: CoverageReport, duplicates: DuplicateReport) -> ExpansionPlan:
    """Turn uncovered conditions into expansion targets, then stop.

    Only grounded dimensions produce targets: a dimension with no inventory
    cannot say what is missing, and guessing would be the invented
    requirements register section 13 forbids. A suite with outstanding
    duplicate candidates is reported too, because adding cases to a suite that
    may already repeat itself is the wrong next step.
    """
    targets: list[ExpansionTarget] = []
    for dimension in coverage.grounded:
        for condition in dimension.uncovered:
            targets.append(
                ExpansionTarget(
                    dimension=dimension.name,
                    condition=condition,
                    reason=(
                        f"{dimension.name} enumerates it and no case covers it: {dimension.note}"
                    ),
                )
            )

    if targets:
        stop = StopReason.GAPS_DOCUMENTED
    elif any(not dimension.denominator_known for dimension in coverage.dimensions):
        stop = StopReason.BLOCKED_BY_EVIDENCE
    else:
        stop = StopReason.OBJECTIVES_MET

    return ExpansionPlan(
        targets=tuple(targets),
        stop_reason=stop,
        duplicate_candidates=len(duplicates.candidates),
    )


# --- behaviour probing -------------------------------------------------------------
#
# Section 6's "missing relevant negative and boundary cases", as a decidable
# question. `coverage_report` above answers "did any case cover this?" by
# citation, which cannot tell a happy path from a boundary probe: a suite of ten
# positive cases that all cite the right segments reports the validations and
# rules as covered, and nothing objects. That is measurably what happened - an
# all-positive suite against a flow declaring two element validations and a
# lockout rule passed every gate with no finding at all.
#
# So this asks the narrower question the specification actually asks: for each
# behaviour the approved flow *declares as a constraint*, is there a case that
# tries to **violate** it? A validation and a rule exist to refuse something, so
# a suite that only ever satisfies them has not tested them.
#
# **Grounded in the flow, never forced.** The denominators are the flow's own
# element validations and rules. A flow that declares none produces no findings,
# which is the correct answer for a simple flow rather than a reason to invent
# an accessibility or concurrency case. Nothing here requires a category the
# flow gives no basis for.

#: Categories that probe a constraint rather than confirm it. A case in any one
#: of these satisfies a declared behaviour; `POSITIVE` and `FUNCTIONAL`
#: deliberately do not, because confirming the happy path is precisely what
#: leaves a validation untested.
PROBING_CATEGORIES = frozenset(
    {
        QATestCategory.NEGATIVE,
        QATestCategory.VALIDATION,
        QATestCategory.EDGE,
        QATestCategory.BUSINESS_RULE,
        QATestCategory.SECURITY,
        QATestCategory.STATE_TRANSITION,
        QATestCategory.EXPLORATORY,
    }
)

#: Language that makes a statement *restrictive* - something is forbidden,
#: bounded, required, refused or conditional. A rule carrying none of this is a
#: statement of fact rather than a constraint, and there is nothing to violate.
#:
#: **Why this exists.** A real flow declared the rule `entry_point`: "The user
#: starts the flow on the STORE home screen at the root path." That is where the
#: flow *begins* - a structural fact the flow states elsewhere as
#: `entry_screen_id` - and `behaviour_coverage` reported it as a constraint with
#: no case trying to break it. There is no such case to write. Asking for one
#: invites exactly the artificial negative test section 5 forbids, and a finding
#: a reader cannot act on is how a report stops being read.
#:
#: Matched on word boundaries so "limit" does not fire inside "unlimited", and
#: deliberately broad on the restrictive side: a false *probeable* costs one
#: findable gap, while a false *structural* silently drops a real one.
_RESTRICTIVE = re.compile(
    r"""\b(?:
        must(?:\s+not)? | cannot | can\s?not | can't | may\s+not
      | shall\s+not | should\s+not | will\s+not | won't
      | not\s+(?:allowed|permitted|valid|accepted)
      | forbidden | prohibited | disallowed | restricted
      | refus\w* | reject\w* | den(?:y|ied|ies) | block\w* | prevent\w*
      | invalid | fail\w* | error\w*
      | lock\w* | expir\w* | timed?\s?out | times\s+out
      | at\s+most | at\s+least | no\s+more\s+than | no\s+fewer\s+than
      | maximum | minimum | max | min | limit\w* | exceed\w* | up\s+to
      | between | only | never | unless | until
      | requir\w* | mandatory | obligatory
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)


def is_probeable(kind: str, description: str) -> bool:
    """Whether trying to *violate* this behaviour is a meaningful test.

    An **element validation is always probeable**, whatever its wording: a
    validation exists in order to refuse something, so there is by definition
    an input it rejects. That is what keeps the real cases - an email format, a
    password length - reported when no case probes them.

    A **rule** is probeable only when it says something restrictive. A rule is
    the flow's catch-all: it carries genuine constraints ("Account locks for 15
    minutes after 5 failures", "At most three requests per day") and also plain
    observations ("The user starts on the home screen", "Product prices include
    tax"). The first kind has a violation; the second does not, and demanding
    one produces a finding nobody can close honestly.
    """
    if kind == "element_validation":
        return True
    return _RESTRICTIVE.search(description) is not None


#: What would close a finding, per behaviour kind. Ordered most-apt first, and
#: only ever categories the behaviour itself justifies.
_WANTED: dict[str, tuple[QATestCategory, ...]] = {
    "element_validation": (
        QATestCategory.VALIDATION,
        QATestCategory.NEGATIVE,
        QATestCategory.EDGE,
    ),
    "screen_rule": (
        QATestCategory.BUSINESS_RULE,
        QATestCategory.NEGATIVE,
        QATestCategory.EDGE,
    ),
    "flow_rule": (
        QATestCategory.BUSINESS_RULE,
        QATestCategory.NEGATIVE,
        QATestCategory.STATE_TRANSITION,
    ),
}


@dataclass(frozen=True)
class DeclaredBehaviour:
    """One constraint the approved flow declares, and how a case could probe it."""

    path: str
    behaviour_id: str
    kind: str
    description: str
    #: The segments this behaviour cites. Empty when the flow states it without
    #: evidence, which changes how a probe is matched - see `behaviour_coverage`.
    segment_ids: tuple[str, ...]
    #: The screen it belongs to, or None for a flow-level rule.
    screen_id: str | None
    #: Test IDs of the probing cases found, empty when none was.
    probed_by: tuple[str, ...] = ()
    #: Whether a violation test is meaningful here at all - see `is_probeable`.
    #: A structural fact is still *declared* and still reported in the totals,
    #: so a reader can see it was considered; it simply owes no probe.
    probeable: bool = True

    @property
    def probed(self) -> bool:
        return bool(self.probed_by)

    @property
    def owes_a_probe(self) -> bool:
        """Probeable, and nothing probes it. The only reportable state."""
        return self.probeable and not self.probed

    @property
    def wanted_categories(self) -> tuple[str, ...]:
        return tuple(category.value for category in _WANTED[self.kind])

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "behaviour_id": self.behaviour_id,
            "kind": self.kind,
            "description": self.description,
            "segment_ids": list(self.segment_ids),
            "screen_id": self.screen_id,
            "probed_by": list(self.probed_by),
            "probeable": self.probeable,
            "wanted_categories": list(self.wanted_categories),
        }


@dataclass(frozen=True)
class BehaviourCoverageReport:
    """Which declared constraints the suite probes, and which it only confirms."""

    behaviours: tuple[DeclaredBehaviour, ...]

    @property
    def ok(self) -> bool:
        """True when every behaviour that owes a probe has one.

        Also true for a flow that declares no constraints at all, and for one
        whose rules are all statements of fact: in both cases there is nothing
        to violate, which is not a gap.
        """
        return all(not behaviour.owes_a_probe for behaviour in self.behaviours)

    @property
    def unprobed(self) -> tuple[DeclaredBehaviour, ...]:
        """The reportable gaps - probeable behaviours that nothing probes."""
        return tuple(b for b in self.behaviours if b.owes_a_probe)

    @property
    def structural(self) -> tuple[DeclaredBehaviour, ...]:
        """Declared behaviours that no violation test could meaningfully cover.

        Kept visible rather than dropped, so a reader can tell "considered and
        owes nothing" from "never looked at".
        """
        return tuple(b for b in self.behaviours if not b.probeable)

    @property
    def probing_case_count(self) -> int:
        return len({t for b in self.behaviours for t in b.probed_by})

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "declared": len(self.behaviours),
            "probeable": sum(1 for b in self.behaviours if b.probeable),
            "structural": [behaviour.behaviour_id for behaviour in self.structural],
            "unprobed": [behaviour.to_dict() for behaviour in self.unprobed],
        }


def _declared_behaviours(flow: Flow) -> list[DeclaredBehaviour]:
    """Every constraint the flow declares, in artifact order."""
    declared: list[DeclaredBehaviour] = []
    for screen_index, screen in enumerate(flow.screens):
        base = f"flow.screens[{screen_index}]"
        for element_index, element in enumerate(screen.elements):
            for index, validation in enumerate(element.validations):
                named = validation.kind or f"rule{index}"
                declared.append(
                    DeclaredBehaviour(
                        path=f"{base}.elements[{element_index}].validations[{index}]",
                        behaviour_id=f"{screen.screen_id}/{element.element_id}#{named}",
                        kind="element_validation",
                        description=validation.description,
                        segment_ids=tuple(ref.segment_id for ref in validation.source_refs),
                        screen_id=screen.screen_id,
                        probeable=is_probeable("element_validation", validation.description),
                    )
                )
        for index, rule in enumerate(screen.rules):
            declared.append(
                DeclaredBehaviour(
                    path=f"{base}.rules[{index}]",
                    behaviour_id=rule.rule_id,
                    kind="screen_rule",
                    description=rule.description,
                    segment_ids=tuple(ref.segment_id for ref in rule.source_refs),
                    screen_id=screen.screen_id,
                    probeable=is_probeable("screen_rule", rule.description),
                )
            )
    for index, rule in enumerate(flow.rules):
        declared.append(
            DeclaredBehaviour(
                path=f"flow.rules[{index}]",
                behaviour_id=rule.rule_id,
                kind="flow_rule",
                description=rule.description,
                segment_ids=tuple(ref.segment_id for ref in rule.source_refs),
                screen_id=None,
                probeable=is_probeable("flow_rule", rule.description),
            )
        )
    return declared


def behaviour_coverage(suite: TestSuite, flow: Flow) -> BehaviourCoverageReport:
    """Which of the flow's declared constraints the suite actually probes.

    A behaviour counts as probed by a case in one of `PROBING_CATEGORIES` -
    checking `category` and `test_type`, because the specification's section 9
    lets a case carry several - matched to the behaviour two ways, in this
    order:

    * **by citation**, where the behaviour cites segments: the case must cite
      one of them. This is the project's traceability contract, so it is the
      honest test of whether the case was written about that constraint.
    * **by screen**, only where the behaviour cites nothing: a flow may state a
      validation without evidence, and a finding no case could ever satisfy
      would be noise. A screen-scoped behaviour is then probed by a probing
      case on that screen, and a flow-level one by any probing case.

    Developer cases count too. A validator or an authorization decision is
    exactly what the prompt's rule 6 sends to the `developer` section, so
    requiring the probe to be a QA case would report a gap a unit test has
    already closed. They match by citation only, having no screen.

    Pure and provider-free, like everything else in this module. It reports;
    it removes nothing and generates nothing.
    """
    qa_probing: list[QATestCase] = [
        case
        for case in suite.qa
        if case.category in PROBING_CATEGORIES
        or any(t in PROBING_CATEGORIES for t in case.test_type)
    ]
    # Developer cases carry no `category`; a unit test written against a rule is
    # a probe by construction, so each is eligible to match by citation.
    cited_by: dict[str, set[str]] = {}
    for case in (*qa_probing, *suite.developer):
        for ref in case.source_refs:
            cited_by.setdefault(ref.segment_id, set()).add(case.test_id)
    on_screen: dict[str, set[str]] = {}
    for case in qa_probing:
        on_screen.setdefault(case.screen_id, set()).add(case.test_id)
    any_probing = {case.test_id for case in qa_probing}

    resolved: list[DeclaredBehaviour] = []
    for behaviour in _declared_behaviours(flow):
        if behaviour.segment_ids:
            found: set[str] = set()
            for segment_id in behaviour.segment_ids:
                found |= cited_by.get(segment_id, set())
        elif behaviour.screen_id is not None:
            found = set(on_screen.get(behaviour.screen_id, set()))
        else:
            found = set(any_probing)
        resolved.append(replace(behaviour, probed_by=tuple(sorted(found))))
    return BehaviourCoverageReport(behaviours=tuple(resolved))
