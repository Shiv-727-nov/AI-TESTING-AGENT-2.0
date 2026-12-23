"""Can this project be executed, and what exactly would run?

One read-only answer, assembled from the things that already decide it: the
approved suite, its pinned flow, the Phase 2 conversion, the project's saved
settings and the API-side configuration. Nothing here converts differently from
the export endpoint, decides eligibility differently from the service, or
invents a capability - it reports what those say, in one payload, before
anything is dispatched.

**Why it exists as its own module.** Execution Setup has to answer "what will
run, and what is stopping the rest" without starting a run, and the Execution
page has to show the same thing beside its button. Both asking the conversion
endpoint and re-deriving eligibility in the browser would put the eligibility
rule in three places, and the browser's copy would be the one that drifts.

**What it refuses to do.** It does not report a developer case as convertible,
because `convert_suite` converts only QA cases - a developer case targets a
function, not a browser. Those cases are listed as explicitly unsupported, with
the reason, so the Developer Report can show them honestly instead of inferring
a verdict from the QA suite. An unsupported case is never counted as ready, and
never as passed.

Offline: no provider, no browser, no HTTP.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.execution.configuration import (
    ResolvedExecutionSettings,
    RunnerCapabilities,
    load_settings,
    resolve_settings,
    runner_capabilities,
)
from app.execution.contract import RUNNER_CONTRACT_VERSION
from app.execution.target import TargetResolution, resolve_target
from app.schemas.testing import TestSuite
from app.testgen.approval_service import TestSuiteApprovalService
from app.testgen.phase2 import CaseOutcome, ExportTier, convert_suite

__all__ = [
    "DEVELOPER_UNSUPPORTED_REASON",
    "ExecutionReadiness",
    "ReadinessFinding",
    "read_readiness",
]

#: Why a developer (unit) case cannot be dispatched to this runner. One string,
#: used by both the readiness view and the developer report, so the two can
#: never give a reader two different reasons.
DEVELOPER_UNSUPPORTED_REASON = (
    "the Phase 2 runner drives a browser. A developer case names a function, a "
    "module or an endpoint and asserts on its return value, which this runner "
    "has no way to call, so the case is not converted and is not executed. It "
    "is reported as unsupported rather than skipped, because a reader must not "
    "read its absence from a run as a pass."
)


@dataclass(frozen=True)
class ReadinessFinding:
    """One thing that would stop, or qualify, a run.

    `blocking` is the distinction the UI needs: a missing runner stops every
    case, while fourteen manual-only cases stop only themselves.
    """

    code: str
    message: str
    blocking: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "blocking": self.blocking,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class ExecutionReadiness:
    """What would run, what would not, and why."""

    project_id: uuid.UUID
    suite_version_no: int
    suite_version_id: uuid.UUID
    flow_version_no: int
    tier: ExportTier
    resolved: ResolvedExecutionSettings
    capabilities: RunnerCapabilities
    #: Which application this project's cases are aimed at, and what was
    #: refused on the way to deciding that. The same resolution the conversion
    #: and the dispatch use, reported so Execution Setup shows the URL that
    #: will actually be consumed rather than one the browser inferred.
    target: TargetResolution
    saved_settings: dict[str, Any] | None
    cases: tuple[dict[str, Any], ...]
    developer_cases: tuple[dict[str, Any], ...]
    findings: tuple[ReadinessFinding, ...]

    @property
    def eligible(self) -> tuple[dict[str, Any], ...]:
        return tuple(case for case in self.cases if case["eligible"])

    @property
    def ready(self) -> bool:
        """True when a run would dispatch at least one case and nothing blocks."""
        return bool(self.eligible) and not any(finding.blocking for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": str(self.project_id),
            "suite_version_no": self.suite_version_no,
            "suite_version_id": str(self.suite_version_id),
            "flow_version_no": self.flow_version_no,
            "tier": self.tier.value,
            "ready": self.ready,
            "runner_contract_version": RUNNER_CONTRACT_VERSION,
            "settings": self.saved_settings,
            "resolved_settings": self.resolved.to_dict(),
            "target": self.target.to_dict(),
            "capabilities": self.capabilities.to_dict(),
            "counts": {
                "qa_total": len(self.cases),
                "eligible": len(self.eligible),
                "withheld": len(self.cases) - len(self.eligible),
                "developer_unsupported": len(self.developer_cases),
            },
            "cases": [dict(case) for case in self.cases],
            "developer_cases": [dict(case) for case in self.developer_cases],
            "findings": [finding.to_dict() for finding in self.findings],
        }


def read_readiness(
    session: Session,
    *,
    project_id: uuid.UUID,
    settings: Settings,
    approvals: TestSuiteApprovalService | None = None,
) -> ExecutionReadiness:
    """Assemble the readiness view. Read-only; raises `NotFoundError` with no
    approved suite, exactly as the export and execute endpoints do.
    """
    from app.execution.service import ExecutionService

    approvals = approvals or TestSuiteApprovalService()
    approved = approvals.approved_suite(session, project_id=project_id, require_live_flow=True)
    flow = ExecutionService._pinned_flow(session, approved)
    segments = ExecutionService._segments(session, project_id)

    resolved = resolve_settings(session, project_id=project_id, settings=settings)
    saved = load_settings(session, project_id=project_id)
    tier = (
        ExportTier.WITH_EXPLORATORY if resolved.include_exploratory else ExportTier.EXECUTION_READY
    )

    target = resolve_target(session, project_id=project_id)
    report = convert_suite(
        approved.test_suite,
        flow,
        segments,
        fallback_target=target.fallback,
        # This project's own declaration, already attributed to it by
        # `resolve_settings`. The readiness screen and the dispatch read the
        # same policy from the same place, so a `NEEDS_AUTH` on the screen is
        # the one the run would produce.
        policy=resolved.authentication,
    )
    cases = tuple(_case_view(outcome, tier, resolved) for outcome in report.outcomes)
    developer = tuple(_developer_view(approved.test_suite))

    return ExecutionReadiness(
        project_id=project_id,
        suite_version_no=approved.version_no,
        suite_version_id=approved.id,
        flow_version_no=approved.flow_version_no,
        tier=tier,
        resolved=resolved,
        capabilities=runner_capabilities(),
        target=target,
        saved_settings=saved.to_dict() if saved else None,
        cases=cases,
        developer_cases=developer,
        findings=tuple(
            _findings(cases, developer, resolved, settings, tier, session, project_id, target)
        ),
    )


# --- per-case views -----------------------------------------------------------


def _case_view(
    outcome: CaseOutcome, tier: ExportTier, resolved: ResolvedExecutionSettings
) -> dict[str, Any]:
    """One QA case as the setup screen needs it.

    Carries the runner payload that *would* be dispatched - re-origined if a
    base URL is configured - so "what will actually run" is answerable without
    starting a run and without the browser re-deriving the rewrite.
    """
    from app.execution.configuration import apply_base_url

    # **The same predicate the dispatch applies**, not the export's. The screen
    # says what a run would execute; answering with `exported_in` promised a
    # case the run then refused, because the gate's status was consulted by
    # neither. One question, asked in one place: see
    # `CaseOutcome.dispatchable_in`.
    eligible = outcome.case is not None and outcome.dispatchable_in(tier)
    payload = (
        apply_base_url(outcome.case.to_dict(), resolved.base_url_override)
        if outcome.case is not None
        else None
    )
    blocking = [problem for problem in outcome.problems if problem.blocks_execution]
    return {
        "test_id": outcome.test_id,
        "name": str(outcome.canonical.get("title") or outcome.canonical.get("name") or ""),
        "audience": "qa",
        "conversion_status": outcome.status.value,
        "readiness": outcome.readiness.value,
        # **What the operator actually asks: what do I have to do?** One status
        # and its reasons, so a screen can group a suite into six piles and
        # each pile names a job. `readiness` above stays exactly as it was and
        # still drives the export tier; this is derived from the same criteria
        # and problems, so the two cannot disagree.
        "execution_readiness": (
            outcome.gate.to_dict()
            if outcome.gate is not None
            else {"status": outcome.gate_status.value, "reasons": [], "kinds": []}
        ),
        "export_tier": outcome.export_tier.value if outcome.export_tier else None,
        "eligible": eligible,
        "supported": outcome.case is not None,
        "reason": None if eligible else _withheld_reason(outcome, tier),
        "blocking_problems": [problem.to_dict() for problem in blocking],
        "unresolved_problems": [problem.to_dict() for problem in outcome.unresolved],
        "unmet_criteria": outcome.assessment.to_dict()["unmet"],
        "runner_case": payload,
        "source_refs": sorted(_case_refs(outcome)),
    }


def _developer_view(suite: TestSuite) -> list[dict[str, Any]]:
    """Every developer case, as explicitly unsupported.

    The Phase 1 identity travels with it - `test_id`, the screen it was written
    against, its source refs - so the Developer Report can link a case to the
    suite version it came from even though no run will ever contain it.

    `grounding` is carried because it is the honest qualifier on the names: a
    case whose `component` was never read from code says so, and a reader must
    not take `PricingEngine.calculate` for a function that exists.

    The canonical echo is redacted the same way `canonical_of` redacts a QA
    case's `test_data`. A developer case's `setup` and `mocks_needed` are free
    text a generator may have filled with a credential, and this payload is
    served to a browser.
    """
    views: list[dict[str, Any]] = []
    for case in suite.developer:
        data = _redacted(case.model_dump(mode="json"))
        views.append(
            {
                "test_id": case.test_id,
                "name": str(data.get("title") or case.test_id),
                "audience": "developer",
                "supported": False,
                "eligible": False,
                "readiness": "unsupported",
                "reason": DEVELOPER_UNSUPPORTED_REASON,
                "screen_id": data.get("screen_id"),
                "component": data.get("component"),
                "function_under_test": data.get("function_under_test"),
                "framework": data.get("framework"),
                "file_path_hint": data.get("file_path_hint"),
                "grounding": data.get("grounding"),
                "assertions": list(data.get("assertions") or []),
                "setup": list(data.get("setup") or []),
                "mocks_needed": list(data.get("mocks_needed") or []),
                #: Written is not run: the canonical status of a developer case
                #: is `NOT_RUN` in the artifact and stays that way.
                "canonical_status": data.get("status"),
                "source_refs": sorted(_refs_of(case.model_dump(mode="json"))),
                "canonical": data,
            }
        )
    return views


def _redacted(data: Any) -> Any:
    """Every string that trips the secret check replaced, at any depth."""
    from app.testgen.phase2.problems import REDACTED, SENSITIVE_VALUE

    if isinstance(data, dict):
        return {key: _redacted(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_redacted(item) for item in data]
    if isinstance(data, str) and SENSITIVE_VALUE.search(data):
        return REDACTED
    return data


# --- findings -----------------------------------------------------------------


def _findings(
    cases: tuple[dict[str, Any], ...],
    developer: tuple[dict[str, Any], ...],
    resolved: ResolvedExecutionSettings,
    settings: Settings,
    tier: ExportTier,
    session: Session,
    project_id: uuid.UUID,
    target: TargetResolution,
) -> list[ReadinessFinding]:
    """Everything that would stop or qualify a run, most severe first."""
    findings: list[ReadinessFinding] = []

    if target.target is None:
        findings.append(
            ReadinessFinding(
                code="no_target_url",
                message=(
                    "this project has no usable target URL, so a case whose evidence "
                    "records none cannot be converted at all. Set the base URL in "
                    "Execution Setup, or give the project the website URL its tests "
                    "are written against."
                ),
                blocking=True,
                details=target.to_dict(),
            )
        )
    else:
        findings.append(
            ReadinessFinding(
                code="target_resolved",
                message=(
                    f"cases whose evidence records no URL will start on "
                    f"{target.target.url}, from {target.target.detail}."
                ),
                blocking=False,
                details=target.target.to_dict(),
            )
        )

    for entry in target.rejected:
        findings.append(
            ReadinessFinding(
                code="invalid_target_url",
                message=(
                    f"{entry.detail} is {entry.value!r}, which cannot be used as a "
                    f"target because {entry.reason}."
                ),
                blocking=False,
                details=entry.to_dict(),
            )
        )

    if settings.execution_mode == "http" and not settings.execution_base_url:
        findings.append(
            ReadinessFinding(
                code="execution_not_configured",
                message=(
                    "no execution service is configured, so nothing can be dispatched. "
                    "Set EXECUTION_BASE_URL on the backend, or set EXECUTION_MODE=local "
                    "to run the vendored runner in this process."
                ),
                blocking=True,
                details={"setting": "EXECUTION_BASE_URL"},
            )
        )
    else:
        # Where a run would be dispatched, stated before anything is. Without
        # this, "configured" was the only thing the screen could say, and the
        # first sign that the address was not an execution service was a
        # dispatch that came back 503 - which reads as an outage rather than as
        # a wrong address. Named, not probed: readiness performs no network I/O.
        findings.append(
            ReadinessFinding(
                code="runner_transport",
                message=(
                    "cases will run in this process using the vendored Phase 2 runner."
                    if settings.execution_mode == "local"
                    else "cases will be dispatched to the execution service at "
                    f"{_runner_address(settings.execution_base_url)}. That address must "
                    "serve the Phase 2 runner, and it is not the application under test."
                ),
                blocking=False,
                details={
                    "execution_mode": settings.execution_mode,
                    "runner_address": (
                        None
                        if settings.execution_mode == "local"
                        else _runner_address(settings.execution_base_url)
                    ),
                },
            )
        )

    if not resolved.configured:
        findings.append(
            ReadinessFinding(
                code="not_configured",
                message=(
                    "this project has no saved execution configuration, so the run will "
                    "use the API-side defaults and the URLs the approved suite cites."
                ),
                blocking=False,
                details=resolved.to_dict(),
            )
        )

    eligible = [case for case in cases if case["eligible"]]
    if not eligible:
        findings.append(
            ReadinessFinding(
                code="no_eligible_tests",
                message=(
                    f"no case in the approved suite is executable in the {tier.value} tier, "
                    "so a run would dispatch nothing."
                ),
                blocking=True,
                details={"qa_total": len(cases), "tier": tier.value},
            )
        )

    withheld = [case for case in cases if not case["eligible"]]
    if withheld:
        findings.append(
            ReadinessFinding(
                code="cases_withheld",
                message=(
                    f"{len(withheld)} of {len(cases)} QA cases cannot be executed and will be "
                    "recorded as BLOCKED with the conversion's own reason."
                ),
                blocking=False,
                details={
                    "test_ids": [case["test_id"] for case in withheld],
                    "by_readiness": _tally(case["readiness"] for case in withheld),
                },
            )
        )

    if developer:
        findings.append(
            ReadinessFinding(
                code="developer_cases_unsupported",
                message=(
                    f"{len(developer)} developer case(s) in this suite cannot be executed by a "
                    "browser runner and are not part of any run."
                ),
                blocking=False,
                details={
                    "test_ids": [case["test_id"] for case in developer],
                    "reason": DEVELOPER_UNSUPPORTED_REASON,
                },
            )
        )

    if resolved.base_url_override:
        findings.append(
            ReadinessFinding(
                code="base_url_overridden",
                message=(
                    "every dispatched case will be re-origined onto "
                    f"{resolved.base_url_override}, keeping the path the approved suite "
                    "cites. Results were not obtained against the recorded origin."
                ),
                blocking=False,
                details={"base_url_override": resolved.base_url_override},
            )
        )

    if tier is ExportTier.WITH_EXPLORATORY:
        findings.append(
            ReadinessFinding(
                code="exploratory_included",
                message=(
                    "the exploratory tier is enabled. Those cases perform their steps and "
                    "assert nothing, so they can only ever be recorded INCONCLUSIVE."
                ),
                blocking=False,
                details={},
            )
        )

    active = _active_run(session, project_id=project_id)
    if active is not None:
        findings.append(
            ReadinessFinding(
                code="run_in_progress",
                message=(
                    "an execution run of this project is already in progress. Starting "
                    "another would dispatch the same cases twice."
                ),
                blocking=True,
                details=active,
            )
        )

    return findings


def _active_run(session: Session, *, project_id: uuid.UUID) -> dict[str, Any] | None:
    """The project's in-flight execution run, if there is one."""
    from app.execution.service import ExecutionService

    try:
        return ExecutionService.active_run(session, project_id=project_id)
    except AppError:  # pragma: no cover - defensive
        return None


# --- helpers ------------------------------------------------------------------


def _withheld_reason(outcome: CaseOutcome, tier: ExportTier) -> str:
    """Why this case will not be dispatched, in the conversion's own words."""
    from app.execution.service import _withheld_reason as service_reason

    return service_reason(outcome, tier)


def _case_refs(outcome: CaseOutcome) -> set[str]:
    from app.execution.service import _case_refs as service_refs

    return set(service_refs(outcome))


def _refs_of(data: dict[str, Any]) -> set[str]:
    """Every segment ID a canonical case's `source_refs` cite, at any depth."""
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("segment_id"), str):
                found.add(value["segment_id"])
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(data)
    return found


def _runner_address(base_url: str | None) -> str:
    """The runner's address as scheme, host and port, and nothing else.

    Any userinfo, path or query is dropped rather than echoed: this string is
    served to a browser, and a deployment is free to put credentials in the
    setting even though this integration never needs them there.
    """
    if not base_url:
        return ""
    from urllib.parse import urlsplit

    parts = urlsplit(base_url.strip())
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return f"{parts.scheme}://{host}" if parts.scheme and host else ""


def _tally(values: Any) -> dict[str, int]:
    tally: dict[str, int] = {}
    for value in values:
        tally[str(value)] = tally.get(str(value), 0) + 1
    return dict(sorted(tally.items()))
