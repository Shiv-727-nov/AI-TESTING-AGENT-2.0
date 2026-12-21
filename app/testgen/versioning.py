"""`test_case_versions` lineage and promotion, shared by everything that writes one.

The `TestCaseVersion` / `TestSuite` binding of the artifact-agnostic core in
`app.artifacts.versioning` (M5.1) — the exact counterpart of
`app.flow.versioning`, which binds the same core to `FlowVersion` / `Flow`.
Every rule below is the core's; this module contributes only the ORM class, the
artifact contract and the label.

That is the point of the extraction: `test_case_versions` was created in M1
with full structural parity to `flow_versions` (same columns, same partial
unique index, same append-only trigger), so a second implementation of the
promotion rules would have been a second set of bugs.

The rules the core owns, from `docs/ARCHITECTURE.md` -> Version promotion:

* rows are append-only — correcting content means inserting a new version,
  never updating an existing one, and a database trigger enforces it;
* `version_no` is `max + 1` per project, and unique per project;
* the new row's parent is whichever row was current, so lineage is a chain;
* the partial unique index `UNIQUE (project_id) WHERE is_current` is **not
  deferrable**, so the old current row is cleared and flushed *before* the new
  one is inserted. The other order trips the index.

Like every service-layer module here, it flushes and never commits: the caller
owns the transaction, so a failed write leaves nothing behind.

Flow and test-suite lineages are independent: `version_no` is `max + 1` *per
table* per project, so a project's first test suite is version 1 however many
flow versions it already has.
"""

import uuid
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.artifacts import versioning as core
from app.models.artifact import TestCaseVersion
from app.models.enums import ArtifactOrigin
from app.schemas.testing import TestSuite
from app.testgen.schemas import TestSuiteVersionSummary, summarize_suite

#: Names the artifact in the core's not-found and conflict messages, so a
#: reviewer reads about a test suite rather than about an "artifact". The flow
#: binding passes "flow" for the same reason.
LABEL = "test suite"

__all__ = [
    "LABEL",
    "append_version",
    "current_version",
    "get_version",
    "list_versions",
    "require_current_version",
    "version_summary",
]


def current_version(session: Session, project_id: uuid.UUID) -> TestCaseVersion | None:
    """The project's current test-suite version, if it has one."""
    return core.current_version(session, TestCaseVersion, project_id)


def get_version(session: Session, project_id: uuid.UUID, version_no: int) -> TestCaseVersion | None:
    """One version of one project's test suite.

    Scoped by `project_id` as well as `version_no`, so a version belonging to
    another project can never be resolved by number alone.
    """
    return core.get_version(session, TestCaseVersion, project_id, version_no)


def list_versions(session: Session, project_id: uuid.UUID) -> list[TestCaseVersion]:
    """One project's test-suite versions, oldest first.

    Ordered by `version_no`, which is unique per project, so the order is the
    lineage. Scoped by `project_id`, so another project's versions can never
    appear in this project's history.

    Not in `app.artifacts.versioning`: the flow side reads its history with its
    own query in `app.api.v1.flow`, so there is nothing to share yet. Promoting
    this to the generic core is the obvious move the first time a second caller
    wants it, and costs nothing then.
    """
    return list(
        session.execute(
            sa.select(TestCaseVersion)
            .where(TestCaseVersion.project_id == project_id)
            .order_by(TestCaseVersion.version_no)
        ).scalars()
    )


def require_current_version(
    session: Session,
    project_id: uuid.UUID,
    version_no: int,
    *,
    field: str = "version_no",
) -> TestCaseVersion:
    """The project's version `version_no`, if it is still the current one.

    The precondition every human-review write shares: an edit may only be based
    on the current version, and an approval may only act on it, so neither
    silently targets an artifact that has since been superseded.

    Raises `NotFoundError` when the project has no such version — the lookup is
    project-scoped, so another project's version is reported as missing rather
    than acted on across the boundary — and `VersionConflictError` when it
    exists but has been superseded. `field` names the caller's own request
    field in the conflict details, so each endpoint's 409 payload speaks the
    language of the request that produced it.
    """
    return core.require_current_version(
        session, TestCaseVersion, project_id, version_no, field=field, label=LABEL
    )


def append_version(
    session: Session,
    *,
    project_id: uuid.UUID,
    suite: TestSuite,
    origin: ArtifactOrigin,
    created_by: str,
    base_version_no: int | None = None,
    generation_scope: dict[str, Any] | None = None,
) -> TestCaseVersion:
    """Insert the next test-suite version and promote it, in the required order.

    The caller is responsible for having validated `suite` first — against the
    traceability contract, and against the approved flow's screen IDs: this
    writes whatever it is given. `artifact` is exactly the `TestSuite` dump and
    nothing else, because it is read back with `TestSuite.model_validate`,
    which forbids extra keys.
    """
    return core.append_version(
        session,
        TestCaseVersion,
        project_id=project_id,
        artifact=suite,
        origin=origin,
        created_by=created_by,
        base_version_no=base_version_no,
        # What this suite claims to cover. `None` - which every existing row
        # has - means the whole approved flow, because that is the only thing a
        # generation could have meant before a subset could be asked for.
        columns=({"generation_scope": generation_scope} if generation_scope is not None else None),
    )


#: Reported when the stored artifact cannot be parsed at all. The summary's
#: count fields are non-negative ints, so this is the only representation
#: available for an artifact nothing can read.
_UNCOUNTABLE = {"qa_count": 0, "developer_count": 0, "cited_segment_count": 0}


def version_summary(version: TestCaseVersion, suite: TestSuite | None) -> TestSuiteVersionSummary:
    """ORM row + its parsed artifact -> the version summary contract.

    `suite` is the artifact already read back through the stored contract.
    `None` is for the one case that must survive an unreadable artifact —
    recording a reviewer's *rejection* of it — and makes the counts zero
    instead of making the row unrepresentable. Every caller that endorses or
    returns an artifact parses it first and never passes `None`.
    """
    return core.version_summary(
        version,
        suite,
        summary_model=TestSuiteVersionSummary,
        summarize=summarize_suite,
        uncountable=_UNCOUNTABLE,
    )
