"""Execution of approved, execution-ready Phase 2 cases (Dev C's runner).

A bounded integration with the Phase 2 execution engine. This backend converts
the approved suite exactly as the export endpoint does, dispatches the cases
that tier makes eligible, and records what the runner reported beside the suite
- never inside it.

**Two transports, one engine.** `client.HttpTransport` POSTs each case to a
separate execution service, which is the deployed arrangement and the default.
`local.LocalTransport` calls the *same* runner in this process, from the
byte-identical copy in `runner/` - which is what lets the integration be
exercised offline against a local fixture, and what lets a single-machine
deployment run execution without standing up a second service. `EXECUTION_MODE`
chooses. Neither transport decides anything: `mapping` reads the runner's own
words for both alike.

**The layers**, in the order a case travels: `contract` names the runner's
vocabulary, `configuration` holds what an operator may decide about a run,
`readiness` answers "what would run, and what is stopping the rest" without
starting anything, `client` / `local` carry one case, `mapping` turns a result
into an `ExecutionStatus` without flattering it, `service` orchestrates and
persists, and `developer_report` reads a run back for a developer - including
the developer cases no browser runner can execute.
"""

from app.execution.client import ExecutionClient, ExecutionUnavailable, HttpTransport
from app.execution.configuration import (
    ExecutionSettings,
    InvalidExecutionConfig,
    ResolvedExecutionSettings,
    RunnerCapabilities,
    apply_base_url,
    load_settings,
    resolve_settings,
    runner_capabilities,
    save_settings,
)
from app.execution.contract import (
    EXECUTE_FUNCTIONAL_PATH,
    RUNNER_ACTIONS,
    RUNNER_CONTRACT_VERSION,
    RUNNER_EXPECTED_TYPES,
    CaseResult,
    FailureKind,
    StepResult,
)
from app.execution.developer_report import UNSUPPORTED_STATUS, read_developer_report
from app.execution.local import LocalTransport
from app.execution.mapping import Verdict, blocked_verdict, map_result
from app.execution.readiness import (
    DEVELOPER_UNSUPPORTED_REASON,
    ExecutionReadiness,
    ReadinessFinding,
    read_readiness,
)
from app.execution.records import latest_execution_statuses
from app.execution.runner import RunnerUnavailable
from app.execution.service import (
    EXECUTION_STAGE,
    CaseRecord,
    ExecutionInProgress,
    ExecutionRun,
    ExecutionService,
    NoEligibleTests,
)

__all__ = [
    "DEVELOPER_UNSUPPORTED_REASON",
    "EXECUTE_FUNCTIONAL_PATH",
    "EXECUTION_STAGE",
    "RUNNER_ACTIONS",
    "RUNNER_CONTRACT_VERSION",
    "RUNNER_EXPECTED_TYPES",
    "UNSUPPORTED_STATUS",
    "CaseRecord",
    "CaseResult",
    "ExecutionClient",
    "ExecutionInProgress",
    "ExecutionReadiness",
    "ExecutionRun",
    "ExecutionService",
    "ExecutionSettings",
    "ExecutionUnavailable",
    "FailureKind",
    "HttpTransport",
    "InvalidExecutionConfig",
    "LocalTransport",
    "NoEligibleTests",
    "ReadinessFinding",
    "ResolvedExecutionSettings",
    "RunnerCapabilities",
    "RunnerUnavailable",
    "StepResult",
    "Verdict",
    "apply_base_url",
    "blocked_verdict",
    "latest_execution_statuses",
    "load_settings",
    "map_result",
    "read_developer_report",
    "read_readiness",
    "resolve_settings",
    "runner_capabilities",
    "save_settings",
]
