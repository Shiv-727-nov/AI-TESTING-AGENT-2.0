"""The Phase 2 execution engine, vendored byte-identically.

See `playwright_runner_README.md` beside this file: `playwright_runner.py` is a
copy of the Phase 2 runner, kept honest by
`tests/test_execution_vendored_runner.py`, and it must not be edited here.

Nothing is imported at package import time. `playwright_runner` imports
`playwright.sync_api` at module scope, and this backend must stay importable -
and unit-testable - on a machine with no browser installed. `load_runner()` is
therefore the only way in, and it raises `RunnerUnavailable` rather than
`ImportError` so a missing browser is reported as configuration rather than a
crash.
"""

from __future__ import annotations

import importlib
from types import ModuleType

from app.core.errors import AppError

__all__ = ["RunnerUnavailable", "load_runner", "runner_source_path"]

_MODULE = "app.execution.runner.playwright_runner"


class RunnerUnavailable(AppError):
    """The vendored runner could not be imported.

    In practice: `playwright` is not installed in this environment. Reported as
    503 for the same reason `ExecutionUnavailable` is - nothing was learned
    about the application, so no case may be recorded as passed or failed.
    """

    code = "execution_runner_unavailable"
    http_status = 503


def load_runner() -> ModuleType:
    """The runner module, imported on first use.

    Raises `RunnerUnavailable` when the import fails, naming the reason. The
    import is cached by `sys.modules`, so repeated calls cost nothing.
    """
    try:
        return importlib.import_module(_MODULE)
    except Exception as exc:  # pragma: no cover - needs a playwright-less env
        raise RunnerUnavailable(
            "the local execution runner could not be imported",
            details={"module": _MODULE, "reason": f"{type(exc).__name__}: {exc}"},
        ) from exc


def runner_source_path() -> str:
    """Where the vendored runner lives, for a diagnostic that must be precise."""
    from pathlib import Path

    return str(Path(__file__).with_name("playwright_runner.py"))
