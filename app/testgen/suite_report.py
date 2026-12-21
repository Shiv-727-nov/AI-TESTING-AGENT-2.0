"""The specification's nine report sections, from stored artifacts (M5.5).

Section 17 asks for a report in nine named sections. This builds them out of
what a project already holds - the approved suite, the flow it was generated
against, that flow's cited segments, the quality gate's findings, the analysis
in `app.testgen.analysis` and the Phase 2 conversion - and nothing else.

**Facts, not narrative.** Each section is structured data a reader can check
against the artifacts, because a generated prose summary is the one thing in a
test report nobody can verify. Section 1 is what the approved flow and the
catalogue say; section 2 separates the requirement statements a reviewer signed
off from the citations a case marked `inferred`; section 3 reports the
categories, levels and priorities the suite actually claims rather than the
techniques it ought to have used.

**Six populations, kept apart.** The summary counts *generated*, *approved*,
*runner-eligible*, *execution-ready*, *exploratory* and *executed* separately,
because they answer different questions and only the first two are the same
number here: everything in this report comes from an approved suite, nothing
in this system has executed a case, and the three middle numbers are Phase 2's.

**Nothing is paid for.** Building a report calls no provider: every number is
recomputed from stored data, so the same request always answers the same way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.schemas.enums import ExecutionStatus
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import QATestCase, TestSuite
from app.testgen.analysis import coverage_report, duplicate_report, expansion_plan
from app.testgen.phase2 import ConversionReport, ExportTier, Readiness
from app.testgen.phase2.problems import LimitationCategory
from app.testgen.quality import QualityProblem, review_warnings

__all__ = ["DEFAULT_BATCH_SIZE", "build_suite_report"]

#: Cases per batch in section 4 when a caller names no size. Large enough that
#: a modest suite arrives whole, small enough that a very large one does not
#: have to. Section 17 forbids silent truncation, so every response says how
#: many batches there are and which one this is.
DEFAULT_BATCH_SIZE = 50

#: Which test-design techniques a claimed category is evidence of. Reported
#: rather than asserted: the suite says what kinds of case it contains, and
#: this names the technique each kind belongs to. A technique nothing in the
#: suite evidences is not listed - the specification's section 5 is a menu to
#: choose from, not a checklist to claim.
_TECHNIQUES: Mapping[str, str] = {
    "positive": "use-case testing",
    "negative": "negative testing and error guessing",
    "edge": "boundary value analysis",
    "validation": "equivalence partitioning",
    "business_rule": "decision table testing",
    "state_transition": "state transition testing",
    "integration": "integration and dependency analysis",
    "security": "risk-based security testing",
    "performance": "performance objective testing",
    "accessibility": "accessibility conformance checks",
    "compatibility": "compatibility matrix testing",
    "concurrency": "concurrency and race analysis",
    "data_integrity": "data integrity checks",
    "regression": "regression and impact analysis",
    "reliability": "failure and recovery testing",
    "exploratory": "exploratory testing",
    "functional": "functional decomposition",
    "ui": "interface interaction testing",
    "api": "contract testing",
}


def _counted(values: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _case_summary(case: QATestCase) -> dict[str, Any]:
    """One case as the report lists it: identity, intent and traceability."""
    return {
        "test_id": case.test_id,
        "title": case.title,
        "objective": case.objective,
        "requirement_reference": case.requirement_reference,
        "application_area": case.application_area,
        "test_type": [member.value for member in case.test_type],
        "test_level": case.test_level,
        "priority": case.priority.value,
        "priority_code": case.priority.code,
        "risk": None if case.risk is None else case.risk.model_dump(mode="json"),
        "screen_id": case.screen_id,
        "steps": len(case.steps),
        "assertions": len(case.assertions),
        "expected_results": list(case.expected_results),
        "status": case.status.value,
        "source_refs": [ref.segment_id for ref in case.source_refs],
    }


#: The statuses that mean a case has not run. `NOT_RUN` is where every case
#: starts; `BLOCKED` is where one ends up when an execution declined to
#: dispatch it, which is not the same as having been tried.
_NOT_EXECUTED = frozenset({ExecutionStatus.NOT_RUN.value, ExecutionStatus.BLOCKED.value})


def build_suite_report(
    suite: TestSuite,
    flow: Flow,
    segments: Sequence[SourceSegment],
    conversion: ConversionReport,
    *,
    project_name: str,
    suite_version_no: int,
    flow_version_no: int,
    approved: bool,
    documents: Sequence[str] = (),
    batch: int = 1,
    batch_size: int = DEFAULT_BATCH_SIZE,
    warnings: Sequence[QualityProblem] | None = None,
    executions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The nine sections, for one stored suite.

    `conversion` is the Phase 2 report for the same suite, passed in rather
    than computed here so this module stays out of the runner's business:
    sections 8 and 9 read its readiness and export tiers, and nothing in here
    decides either.

    `batch` and `batch_size` page section 4 only. The other sections describe
    the whole suite however the cases are paged, because a coverage matrix for
    a tenth of a suite would be misleading.

    `executions` is `test_id -> ExecutionStatus` from
    `app.execution`, for a suite something has actually run. Omitted - or
    empty - leaves `executed` at zero and the stored `NOT_RUN` statuses
    standing, which is the honest answer for a suite nobody has executed. It
    changes no conversion status, no readiness and no export tier: a case that
    ran is not a case that converted differently.
    """
    cases = suite.qa
    ran = dict(executions or {})
    duplicates = duplicate_report(suite)
    coverage = coverage_report(suite, flow, segments)
    expansion = expansion_plan(coverage, duplicates)
    found = list(warnings if warnings is not None else review_warnings(suite))

    total = len(cases)
    size = max(1, batch_size)
    batch_count = max(1, -(-total // size)) if total else 1
    index = min(max(1, batch), batch_count)
    window = cases[(index - 1) * size : index * size]

    by_readiness: dict[str, list[str]] = {member.value: [] for member in Readiness}
    for outcome in conversion.outcomes:
        by_readiness[outcome.readiness.value].append(outcome.test_id)

    inferred = [
        {
            "test_id": case.test_id,
            "segment_id": ref.segment_id,
            "reason": ref.inference_reason,
        }
        for case in cases
        for ref in case.source_refs
        if ref.confidence.value == "inferred"
    ]

    return {
        "report_version": 1,
        "sections": [
            "scenario_understanding",
            "requirements_and_assumptions",
            "test_design",
            "test_cases",
            "coverage_matrix",
            "duplicate_analysis",
            "unresolved_questions",
            "execution_readiness",
            "final_summary",
        ],
        # --- 1 -------------------------------------------------------------
        "scenario_understanding": {
            "project": project_name,
            "application": flow.name,
            "description": flow.description,
            "entry_screen": flow.entry_screen_id,
            "documents": list(documents),
            "screens": [
                {
                    "screen_id": screen.screen_id,
                    "name": screen.name,
                    "elements": len(screen.elements),
                    "actions": len(screen.actions),
                    "rules": len(screen.rules),
                }
                for screen in flow.screens
            ],
            "navigation_edges": len(flow.navigation),
            "cited_segments": len(segments),
            "note": (
                "What the approved flow and the cited catalogue say. The flow is "
                "the specification this suite was written against; it was "
                "reconstructed from the documents above and signed off by a "
                "reviewer."
            ),
        },
        # --- 2 -------------------------------------------------------------
        "requirements_and_assumptions": {
            "explicit_requirements": [
                {
                    "rule_id": rule.rule_id,
                    "description": rule.description,
                    "source_refs": [ref.segment_id for ref in rule.source_refs],
                }
                for rule in [
                    *flow.rules,
                    *(rule for screen in flow.screens for rule in screen.rules),
                ]
            ],
            "derived_conditions": [
                {
                    "element": f"{screen.screen_id}/{element.element_id}",
                    "kind": validation.kind,
                    "description": validation.description,
                    "source_refs": [ref.segment_id for ref in validation.source_refs],
                }
                for screen in flow.screens
                for element in screen.elements
                for validation in element.validations
            ],
            "requirement_references_cited": sorted(
                {case.requirement_reference for case in cases if case.requirement_reference}
            ),
            "assumptions": inferred,
            "exploratory_objectives": [
                case.test_id
                for case in cases
                if "exploratory" in [member.value for member in case.test_type]
            ],
            "note": (
                "Explicit requirements are the rules a reviewer approved, with "
                "their citations. Derived conditions are the validations the "
                "flow records per control. Assumptions are the citations a case "
                "marked `inferred`, with the reason it gave - this project has "
                "no requirements register, so a reference is only listed when a "
                "case names one."
            ),
        },
        # --- 3 -------------------------------------------------------------
        "test_design": {
            "categories": _counted([member.value for case in cases for member in case.test_type]),
            "levels": _counted([case.test_level or "unstated" for case in cases]),
            "priorities": _counted([case.priority.value for case in cases]),
            "priority_codes": _counted([case.priority.code for case in cases]),
            "risk_stated": sum(1 for case in cases if case.risk is not None),
            "techniques_evidenced": sorted(
                {
                    _TECHNIQUES[member.value]
                    for case in cases
                    for member in case.test_type
                    if member.value in _TECHNIQUES
                }
            ),
            "note": (
                "What the suite claims, not what it ought to claim. A technique "
                "is listed because a case of that category evidences it; "
                "section 5's other techniques are not asserted."
            ),
        },
        # --- 4 -------------------------------------------------------------
        "test_cases": {
            "total": total,
            "batch": index,
            "batch_size": size,
            "batch_count": batch_count,
            "cases_in_batch": len(window),
            "truncated": False,
            "cases": [_case_summary(case) for case in window],
            "note": (
                "Section 4 of the specification, paged. Nothing is dropped: "
                f"batch {index} of {batch_count} holds {len(window)} of {total} "
                "cases, and the full canonical artifact is served by the "
                "approved-suite endpoint."
            ),
        },
        # --- 5, 6 ----------------------------------------------------------
        "coverage_matrix": coverage.to_dict(),
        "duplicate_analysis": duplicates.to_dict(),
        # --- 7 -------------------------------------------------------------
        "unresolved_questions": {
            "quality_warnings": [problem.to_dict() for problem in found],
            "conversion_gaps": [
                problem.to_dict() for problem in conversion.problems if problem.blocks_execution
            ],
            "unresolved_assertions": [
                problem.to_dict()
                for outcome in conversion.outcomes
                for problem in outcome.unresolved
            ],
            "blocked_coverage_dimensions": [
                {"dimension": dimension.name, "note": dimension.note}
                for dimension in coverage.dimensions
                if not dimension.denominator_known
            ],
            "expansion_plan": expansion.to_dict(),
            "note": (
                "Everything the pipeline could not settle: what a case left "
                "out that its evidence carried, what conversion could not "
                "resolve, what no assertion can express, and the dimensions "
                "nothing in the inputs enumerates."
            ),
        },
        # --- 8 -------------------------------------------------------------
        "execution_readiness": {
            "by_readiness": {name: sorted(ids) for name, ids in by_readiness.items()},
            "export_tiers": {
                tier.value: [case["id"] for case in conversion.artifact(tier)]
                for tier in ExportTier
            },
            "needs_locator_discovery": sorted(
                {
                    problem.test_id
                    for problem in conversion.problems
                    if problem.kind.value in {"missing_locator", "ambiguous_locator"}
                }
            ),
            "needs_test_data": sorted(
                {
                    problem.test_id
                    for problem in conversion.problems
                    if problem.kind.value in {"missing_value", "sensitive_test_data"}
                }
            ),
            # Derived from the canonical limitation category rather than from a
            # hand-listed kind. Same cases today; the difference is that a new
            # kind meaning "state nobody arranged" lands here automatically
            # instead of being silently absent until someone notices.
            "needs_environment_setup": sorted(
                {
                    problem.test_id
                    for problem in conversion.problems
                    if problem.limitation is LimitationCategory.ENVIRONMENT_REQUIRED
                }
            ),
            # **Who owes the fix, and what sort of shortfall it is.** The three
            # buckets above answer "what work is needed" for the kinds someone
            # thought to list. These answer it for every blocking problem, from
            # the `DIAGNOSIS` table, which is why they cannot fall behind: 54
            # ParcelPilot cases all reported `missing_locator` and had six
            # causes owed to four different people, and a bucket list could not
            # have shown that.
            "by_responsible_stage": conversion.responsible_stages(),
            "by_limitation": conversion.limitations(),
            "manual_only": sorted(by_readiness[Readiness.MANUAL_ONLY.value]),
            "note": (
                "Readiness is per runner and per evidence, and it is not a "
                "result: an execution-ready case has still been run by nobody."
            ),
        },
        # --- 9 -------------------------------------------------------------
        "final_summary": {
            "populations": {
                "generated": total,
                "approved": total if approved else 0,
                "runner_eligible": len(conversion.artifact(ExportTier.WITH_EXPLORATORY)),
                "execution_ready": len(by_readiness[Readiness.EXECUTION_READY.value]),
                "exploratory": len(by_readiness[Readiness.EXPLORATORY.value]),
                # Cases something in this system has actually run. Counted from
                # the execution records, never from readiness: being ready to
                # run and having run are the two things this report exists to
                # keep apart.
                #
                # `BLOCKED` does not count. It is the status of a case an
                # execution *declined* to dispatch - outside the tier, or with
                # a blocking conversion problem - so counting it as executed
                # would be the same overstatement as counting readiness.
                "executed": sum(
                    1
                    for case in cases
                    if ran.get(case.test_id, ExecutionStatus.NOT_RUN.value) not in _NOT_EXECUTED
                ),
            },
            "developer_cases": len(suite.developer),
            "by_category": _counted([member.value for case in cases for member in case.test_type]),
            "by_priority": _counted([case.priority.value for case in cases]),
            "by_readiness": {name: len(ids) for name, ids in by_readiness.items()},
            "conversion": conversion.counts(),
            "requirement_coverage": {
                dimension.name: dimension.percentage
                for dimension in coverage.grounded
                if dimension.kind == "requirement"
            },
            "known_gaps": len(expansion.targets),
            "clarifications_required": len(found)
            + sum(1 for outcome in conversion.outcomes for _ in outcome.unresolved),
            # The stored canonical status, overlaid with what an execution
            # recorded for that case. The artifact itself is unchanged - its
            # `status` is still `NOT_RUN`, because an approved suite is
            # immutable - so this is the one place the two are combined, and
            # only for a case an execution record names.
            "execution_status": _counted(
                [ran.get(case.test_id, case.status.value) for case in cases]
            ),
            "suite_version_no": suite_version_no,
            "flow_version_no": flow_version_no,
            "note": (
                "Six populations, kept apart on purpose. `approved` is the "
                "suite a reviewer signed off; `runner_eligible` is what Phase 2 "
                "can serve for one runner; `execution_ready` is what can verify "
                "its own objective; `exploratory` runs and verifies nothing; "
                "`executed` is what an execution run recorded, which is zero "
                "until one has happened. A case's stored status stays "
                "`NOT_RUN` either way: the approved artifact is immutable and "
                "an execution is a record beside it. No claim of complete "
                "coverage is made or implied."
            ),
        },
    }
