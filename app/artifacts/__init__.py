"""Artifact-agnostic cores shared by every generated artifact (M5.1).

Two rule sets that must exist exactly once, because a second copy is a second
set of bugs:

* `traceability` — the source-traceability problem model and the loop that
  checks one `SourceRef`. Pure: the caller supplies both the claims and the
  allowed segment IDs.
* `versioning` — append-only `version_no` / lineage / `is_current` promotion,
  parameterized over the artifact-version ORM class.

`app.flow.traceability` and `app.flow.versioning` are thin wrappers over these
and keep their own public APIs, so M3 and M4 are unaffected.

Importing this package pulls in **no SQLAlchemy**: `versioning` is DB-aware, so
its names resolve on first attribute access (PEP 562), the same way `app.llm`
defers its vendor SDKs. That is what keeps
`tests/test_flow_traceability.py::test_traceability_module_imports_no_database_or_vendor_sdk`
passing now that `app.flow.traceability` imports from here.
"""

from typing import TYPE_CHECKING, Any

from app.artifacts.traceability import (
    Origin,
    ProblemKind,
    SourceRefProblem,
    TraceabilityCoverage,
    TraceabilityReport,
    TracedClaim,
    check_claims,
    child_path,
    validate_claims,
)

if TYPE_CHECKING:
    from app.artifacts.versioning import (
        append_version,
        current_version,
        get_version,
        require_current_version,
        version_fields,
        version_summary,
    )

_LAZY = {
    "append_version": "app.artifacts.versioning",
    "current_version": "app.artifacts.versioning",
    "get_version": "app.artifacts.versioning",
    "require_current_version": "app.artifacts.versioning",
    "version_fields": "app.artifacts.versioning",
    "version_summary": "app.artifacts.versioning",
}

__all__ = [
    "Origin",
    "ProblemKind",
    "SourceRefProblem",
    "TraceabilityCoverage",
    "TraceabilityReport",
    "TracedClaim",
    "append_version",
    "check_claims",
    "child_path",
    "current_version",
    "get_version",
    "require_current_version",
    "validate_claims",
    "version_fields",
    "version_summary",
]


def __getattr__(name: str) -> Any:
    """Import the DB-aware versioning core on first use (PEP 562)."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    return getattr(import_module(module_name), name)
