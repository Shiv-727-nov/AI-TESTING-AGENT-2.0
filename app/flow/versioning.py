"""`flow_versions` lineage and promotion, shared by everything that writes one.

Extracted verbatim from `FlowReconstructionService._persist_version` (M3) so
that M4's review service appends a human-edited version through *exactly* the
same code path rather than a parallel implementation of the same rules. M3's
service now delegates here; its behaviour is unchanged.

**Since M5.1 the rules themselves live in `app.artifacts.versioning`**, which
is parameterized over the artifact-version ORM class and knows nothing about
flows. This module is the `FlowVersion` / `Flow` binding of that core: every
function below keeps the signature and behaviour it had, so M3 and M4 callers
are unaffected, and a second artifact table reuses the core rather than copying
it.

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
"""

import uuid

from sqlalchemy.orm import Session

from app.artifacts import versioning as core
from app.flow.schemas import FlowVersionSummary, summarize_flow
from app.models.artifact import FlowVersion
from app.models.enums import ArtifactOrigin
from app.schemas.flow import Flow

#: Names `flow_versions` in the core's not-found and conflict messages, so both
#: read exactly as they did before the extraction.
LABEL = "flow"


def current_version(session: Session, project_id: uuid.UUID) -> FlowVersion | None:
    """The project's current flow version, if it has one."""
    return core.current_version(session, FlowVersion, project_id)


def get_version(session: Session, project_id: uuid.UUID, version_no: int) -> FlowVersion | None:
    """One version of one project's flow.

    Scoped by `project_id` as well as `version_no`, so a version belonging to
    another project can never be resolved by number alone.
    """
    return core.get_version(session, FlowVersion, project_id, version_no)


def require_current_version(
    session: Session,
    project_id: uuid.UUID,
    version_no: int,
    *,
    field: str = "version_no",
) -> FlowVersion:
    """The project's version `version_no`, if it is still the current one.

    The precondition both human-review writes share: an edit may only be based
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
        session, FlowVersion, project_id, version_no, field=field, label=LABEL
    )


def append_version(
    session: Session,
    *,
    project_id: uuid.UUID,
    flow: Flow,
    origin: ArtifactOrigin,
    created_by: str,
    base_version_no: int | None = None,
) -> FlowVersion:
    """Insert the next flow version and promote it, in the required order.

    The caller is responsible for having validated `flow` first: this writes
    whatever it is given. `artifact` is exactly the `Flow` dump and nothing
    else, because it is read back with `Flow.model_validate`, which forbids
    extra keys.
    """
    return core.append_version(
        session,
        FlowVersion,
        project_id=project_id,
        artifact=flow,
        origin=origin,
        created_by=created_by,
        base_version_no=base_version_no,
    )


#: Reported when the stored artifact cannot be parsed at all. The summary's
#: count fields are non-negative ints, so this is the only representation
#: available for an artifact nothing can read.
_UNCOUNTABLE = {"screen_count": 0, "rule_count": 0, "cited_segment_count": 0}


def version_summary(version: FlowVersion, flow: Flow | None) -> FlowVersionSummary:
    """ORM row + its parsed artifact -> the version summary contract.

    `flow` is the artifact already read back through the stored contract.
    `None` is for the one case that must survive an unreadable artifact —
    recording a reviewer's *rejection* of it — and makes the counts zero
    instead of making the row unrepresentable. Every caller that endorses or
    returns an artifact parses it first and never passes `None`.
    """
    return core.version_summary(
        version,
        flow,
        summary_model=FlowVersionSummary,
        summarize=summarize_flow,
        uncountable=_UNCOUNTABLE,
    )
