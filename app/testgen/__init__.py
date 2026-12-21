"""QA and developer test generation (M5).

The pipeline this package serves::

    approved FlowVersion
      -> prompt (this package)
      -> LLM -> TestSuite JSON
      -> traceability validation (this package)
      -> immutable TestCaseVersion (this package)

What is implemented:

* `prompt` — deterministic prompt assembly. Imports `TRACEABILITY_RULES` and
  `LANGUAGE_RULES` from `app.flow.prompt` rather than restating them, so the
  contract cannot drift between the two artifacts.
* `traceability` — the `TestSuite` claim walker, bound to the artifact-agnostic
  rules in `app.artifacts.traceability`.
* `versioning` — the `TestCaseVersion` binding of `app.artifacts.versioning`.
* `schemas` — the stored-version and generation-run wire contracts.
* `service` — the orchestration: approved flow -> prompt -> LLM -> validation
  -> `TestCaseVersion` -> `ProcessingRun.test_case_version_id`.

**The generation gate is a flow approval record**, resolved through
`app.flow.approval_service.FlowApprovalService.approved_flow`. `projects.status`
is deliberately not used: nothing in the codebase writes `flow_approved`, so a
status gate would refuse every real project.

**Not implemented yet:** the API endpoints, human review and approval of a
suite, and Excel export.

Importing this package pulls in **no SQLAlchemy**: `versioning` and `service`
are DB-aware, so their names resolve on first attribute access (PEP 562), the
same way `app.artifacts` defers its own. That is what keeps the purity tests
for `prompt` and `traceability` passing.
"""

from typing import TYPE_CHECKING, Any

from app.testgen.prompt import PROMPT_VERSION, TestGenPrompt, build_test_suite_prompt
from app.testgen.traceability import (
    ClaimKind,
    check_traceability,
    validate_traceability,
    walk_claims,
)

if TYPE_CHECKING:
    from app.testgen.service import (
        MAX_REPAIR_ATTEMPTS,
        PURPOSE,
        REPAIR_PURPOSE,
        TestGenerationService,
    )
    from app.testgen.versioning import (
        append_version,
        current_version,
        get_version,
        require_current_version,
        version_summary,
    )

_LAZY = {
    "MAX_REPAIR_ATTEMPTS": "app.testgen.service",
    "PURPOSE": "app.testgen.service",
    "REPAIR_PURPOSE": "app.testgen.service",
    "TestGenerationService": "app.testgen.service",
    "append_version": "app.testgen.versioning",
    "current_version": "app.testgen.versioning",
    "get_version": "app.testgen.versioning",
    "require_current_version": "app.testgen.versioning",
    "version_summary": "app.testgen.versioning",
}

__all__ = [
    "MAX_REPAIR_ATTEMPTS",
    "PROMPT_VERSION",
    "PURPOSE",
    "REPAIR_PURPOSE",
    "ClaimKind",
    "TestGenPrompt",
    "TestGenerationService",
    "append_version",
    "build_test_suite_prompt",
    "check_traceability",
    "current_version",
    "get_version",
    "require_current_version",
    "validate_traceability",
    "version_summary",
    "walk_claims",
]


def __getattr__(name: str) -> Any:
    """Import the DB-aware versioning binding on first use (PEP 562)."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    return getattr(import_module(module_name), name)
