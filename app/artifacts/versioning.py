"""Append-only artifact version lineage and promotion, for any artifact table.

Extracted from `app.flow.versioning` (M3/M4), which now delegates here with its
public API unchanged. The rules below are subtle and order-dependent, so they
exist once: a second artifact table passes its own ORM class instead of
reimplementing them.

The module is parameterized over the ORM class, not over `FlowVersion`. Any
table built from `app.models.artifact.ArtifactVersionMixin` qualifies — it must
carry `id`, `project_id`, `parent_version_id`, `version_no`, `origin`,
`artifact`, `created_by`, `is_current` and `created_at`. Nothing here imports
`FlowVersion` or `Flow`.

The rules this module owns, from `docs/ARCHITECTURE.md` -> Version promotion:

* rows are append-only — correcting content means inserting a new version,
  never updating an existing one, and a database trigger enforces it;
* `version_no` is `max + 1` per project, and unique per project;
* the new row's parent is whichever row was current, so lineage is a chain;
* the partial unique index `UNIQUE (project_id) WHERE is_current` is **not
  deferrable**, so the old current row is cleared and flushed *before* the new
  one is inserted. The other order trips the index.

Like every service-layer module here, it flushes and never commits: the caller
owns the transaction, so a failed write leaves nothing behind.
"""

import uuid
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.artifacts.traceability import Origin
from app.core.errors import NotFoundError, VersionConflictError
from app.models.enums import ArtifactOrigin

#: One row of an artifact-version table, e.g. `FlowVersion` or
#: `TestCaseVersion`. Unbound on purpose: SQLAlchemy's declarative attributes
#: do not describe structurally, and the required columns are documented in the
#: module header instead of half-expressed as a Protocol.
VersionT = TypeVar("VersionT")

#: The wire contract a caller projects a version row onto, e.g.
#: `app.flow.schemas.FlowVersionSummary`.
SummaryT = TypeVar("SummaryT", bound=BaseModel)

#: Used in messages when a caller names no artifact of its own.
DEFAULT_LABEL = "artifact"


def current_version(
    session: Session, model: type[VersionT], project_id: uuid.UUID
) -> VersionT | None:
    """The project's current version of this artifact, if it has one."""
    return session.execute(
        sa.select(model).where(model.project_id == project_id, model.is_current)  # type: ignore[attr-defined]
    ).scalar_one_or_none()


def get_version(
    session: Session, model: type[VersionT], project_id: uuid.UUID, version_no: int
) -> VersionT | None:
    """One version of one project's artifact.

    Scoped by `project_id` as well as `version_no`, so a version belonging to
    another project can never be resolved by number alone.
    """
    return session.execute(
        sa.select(model).where(
            model.project_id == project_id,  # type: ignore[attr-defined]
            model.version_no == version_no,  # type: ignore[attr-defined]
        )
    ).scalar_one_or_none()


def require_current_version(
    session: Session,
    model: type[VersionT],
    project_id: uuid.UUID,
    version_no: int,
    *,
    field: str = "version_no",
    label: str = DEFAULT_LABEL,
) -> VersionT:
    """The project's version `version_no`, if it is still the current one.

    The precondition every human-review write shares: an edit may only be based
    on the current version, and an approval may only act on it, so neither
    silently targets an artifact that has since been superseded.

    Raises `NotFoundError` when the project has no such version — the lookup is
    project-scoped, so another project's version is reported as missing rather
    than acted on across the boundary — and `VersionConflictError` when it
    exists but has been superseded. `field` names the caller's own request
    field in the conflict details, so each endpoint's 409 payload speaks the
    language of the request that produced it. `label` names the artifact in
    both messages, so a reviewer reads about a flow or a test suite, never an
    "artifact".
    """
    version = get_version(session, model, project_id, version_no)
    if version is None:
        raise NotFoundError(f"project {project_id} has no {label} version {version_no}")

    if not version.is_current:  # type: ignore[attr-defined]
        current = current_version(session, model, project_id)
        raise VersionConflictError(
            f"{label} version {version_no} is no longer the current version",
            details={
                field: version_no,
                "current_version_no": (
                    current.version_no if current is not None else None  # type: ignore[attr-defined]
                ),
            },
        )
    return version


def append_version(
    session: Session,
    model: type[VersionT],
    *,
    project_id: uuid.UUID,
    artifact: BaseModel,
    origin: ArtifactOrigin,
    created_by: str,
    columns: dict[str, Any] | None = None,
    base_version_no: int | None = None,
) -> VersionT:
    """Insert the next version of this artifact and promote it, in the required order.

    **One append per project at a time** (review item R-14). The project row is
    locked first, so two concurrent appends - two edits, an edit and a
    generation - queue instead of racing for the same `version_no`, which used
    to surface as a 500 from the unique index and discard the second (possibly
    paid) result. The lock is held until the caller's transaction ends.

    `base_version_no` is the version a human edit was made against. Checked
    again *after* the lock, because the earlier `require_current` check ran
    before it: if another write landed in between, the edit is refused with a
    409 rather than silently replacing a version its author never saw. A
    generation passes `None` and simply chains onto whatever is current.

    The caller is responsible for having validated `artifact` first: this
    writes whatever it is given. The stored `artifact` column is exactly the
    contract dump and nothing else, because it is read back through that same
    contract, which forbids extra keys.

    `columns` sets additional columns of `model` on the INSERT - metadata about
    how the version was produced, as distinct from the artifact itself. It has to
    happen here rather than afterwards: these rows are append-only, enforced by a
    trigger that rejects any UPDATE touching a column other than `is_current`.
    """
    from app.models import Project

    session.execute(sa.select(Project.id).where(Project.id == project_id).with_for_update())
    # Re-read under the lock, past anything this session already holds in its
    # identity map: another transaction may have promoted a newer row.
    current = session.execute(
        sa.select(model)
        .where(model.project_id == project_id, model.is_current)  # type: ignore[attr-defined]
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()
    if base_version_no is not None:
        current_no = current.version_no if current is not None else None  # type: ignore[attr-defined]
        if current_no != base_version_no:
            raise VersionConflictError(
                "the version this edit was based on was replaced while it was being saved",
                details={"base_version_no": base_version_no, "current_version_no": current_no},
            )

    highest = session.execute(
        sa.select(sa.func.max(model.version_no)).where(model.project_id == project_id)  # type: ignore[attr-defined]
    ).scalar()

    # Clear the old current row first: the partial unique index is not
    # deferrable, so both rows may never be current at the same instant.
    if current is not None:
        current.is_current = False  # type: ignore[attr-defined]
        session.flush()

    version = model(
        project_id=project_id,
        parent_version_id=current.id if current is not None else None,  # type: ignore[attr-defined]
        version_no=(highest or 0) + 1,
        origin=origin,
        # `mode="json"` guarantees JSON-native types for JSONB while comparing
        # equal to `artifact.model_dump()`.
        artifact=artifact.model_dump(mode="json"),
        created_by=created_by,
        is_current=True,
        **(columns or {}),
    )
    session.add(version)
    session.flush()
    return version


def version_fields(version: Any) -> dict[str, Any]:
    """The columns every artifact-version summary carries, whatever the artifact.

    `origin` is converted to the pure `Origin` mirror, so a summary contract
    never has to import the ORM enum.
    """
    return {
        "id": version.id,
        "version_no": version.version_no,
        "parent_version_id": version.parent_version_id,
        "origin": Origin(version.origin.value),
        "is_current": version.is_current,
        "created_by": version.created_by,
        "created_at": version.created_at,
    }


def version_summary(
    version: Any,
    artifact: BaseModel | None,
    *,
    summary_model: type[SummaryT],
    summarize: Callable[[Any], Mapping[str, int]],
    uncountable: Mapping[str, int],
) -> SummaryT:
    """ORM row + its parsed artifact -> the caller's version summary contract.

    `artifact` is the stored artifact already read back through its contract.
    `None` is for the one case that must survive an unreadable artifact —
    recording a reviewer's *rejection* of it — and makes `uncountable` supply
    the counts instead of making the row unrepresentable. Every caller that
    endorses or returns an artifact parses it first and never passes `None`.

    `summarize` derives the artifact-specific count fields; `uncountable` is
    the value for each of those fields when nothing can read the artifact.
    """
    return summary_model(
        **version_fields(version),
        **(summarize(artifact) if artifact is not None else uncountable),
    )
