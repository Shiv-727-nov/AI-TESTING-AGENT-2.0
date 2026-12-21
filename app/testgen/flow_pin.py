"""Which flow version a stored test suite belongs to (M6).

A suite is only meaningful relative to one flow version. M5 recorded that:
`ProcessingRun.input_summary["flow_version_id"]` names the approved flow the
generation ran against, and `ProcessingRun.test_case_version_id` links the run
to the suite it produced. `GenerateTestsResponse` returns the same pair, so the
fact is already in the API — it was simply never read back.

**Why reading it back matters.** Review, approval and export all have to answer
"which screens may this suite's cases name?", and the tempting answer — *the
currently approved flow* — is wrong. A project may have been re-approved
against a newer flow since the suite was generated. Validating an old suite
against a new flow would either reject cases that were correct when written, or
silently retarget them: the suite would claim to test screens of a flow it was
never generated from. So the pin is resolved from the artifact's own history,
not from the project's current state.

**Human edits inherit the pin.** An edited version has no `ProcessingRun` of
its own, so the lineage is walked — `parent_version_id` by
`parent_version_id` — until a version with a generation run is found. That
makes the pin a property of the whole lineage: edit a suite ten times and all
eleven versions answer with the same flow version, which is what "pinned"
means.

**No migration.** The alternative is a `flow_version_id` column on
`test_case_versions`, which would be the better long-term home — but every fact
it would hold is already stored and reachable, the lineage walk is bounded by
the version chain, and a column plus a migration plus a backfill is not
something to add when the data is already there. Noted as the obvious
follow-up if the walk ever shows up in a profile.

No LLM, no provider, no prompt: this is two queries and a loop.
"""

import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.models.artifact import FlowVersion, TestCaseVersion
from app.models.processing import ProcessingRun
from app.schemas.flow import Flow

__all__ = [
    "CATALOGUE_KEY",
    "PinnedFlow",
    "generation_catalogue",
    "pinned_flow",
    "suite_citable_ids",
]

#: Where `app.testgen.service._start_run` records the flow the generation ran
#: against. A constant so the reader and the writer cannot drift apart
#: silently; a test asserts the key is really there after a generation.
FLOW_VERSION_KEY = "flow_version_id"

#: Where the generation run records the segment IDs its prompt's catalogue
#: listed (R-17). Absent on runs from before it was recorded.
CATALOGUE_KEY = "catalogue_segment_ids"


class PinnedFlow:
    """The flow version a suite version is pinned to, parsed and identified.

    Deliberately not a Pydantic model: it is an internal result, and its
    `flow_version_no` already reaches the wire through
    `app.testgen.schemas.TestSuiteApprovalResponse`.
    """

    __slots__ = ("flow", "version_id", "version_no")

    def __init__(self, *, flow: Flow, version_id: uuid.UUID, version_no: int) -> None:
        self.flow = flow
        self.version_id = version_id
        self.version_no = version_no


def _generating_run(session: Session, version_id: uuid.UUID) -> ProcessingRun | None:
    """The run that produced this suite version, if one did.

    Ordered newest-first for determinism: nothing forbids two runs naming the
    same version, and a stable answer beats an arbitrary one.

    **Filtered on `FLOW_VERSION_KEY`**, which is what makes it "the run that
    *produced* this version" rather than "the latest run that mentions it".
    Other stages reference a suite version too - `app.execution` pins the
    approved suite its run executed - and without this filter the newest of
    those would shadow the generation run and the pin would read as missing.
    The key is the one thing this function's caller needs, so requiring it
    changes no answer that previously resolved.
    """
    return session.execute(
        sa.select(ProcessingRun)
        .where(
            ProcessingRun.test_case_version_id == version_id,
            ProcessingRun.input_summary[FLOW_VERSION_KEY].astext.isnot(None),
        )
        .order_by(ProcessingRun.created_at.desc(), ProcessingRun.id.desc())
        .limit(1)
    ).scalar_one_or_none()


def _lineage_run(
    session: Session, *, project_id: uuid.UUID, version: TestCaseVersion
) -> ProcessingRun | None:
    """The generation run of `version` or of the nearest ancestor that has one."""
    seen: set[uuid.UUID] = set()
    current: TestCaseVersion | None = version
    while current is not None and current.id not in seen:
        seen.add(current.id)
        run = _generating_run(session, current.id)
        if run is not None:
            return run
        if current.parent_version_id is None:
            return None
        current = session.execute(
            sa.select(TestCaseVersion).where(
                TestCaseVersion.id == current.parent_version_id,
                TestCaseVersion.project_id == project_id,
            )
        ).scalar_one_or_none()
    return None


def generation_catalogue(
    session: Session, *, project_id: uuid.UUID, version: TestCaseVersion
) -> frozenset[str] | None:
    """The segment IDs the generating prompt's catalogue listed (R-17).

    An edit or approval of this suite may cite exactly what the generator was
    allowed to cite - the approved flow's own citations plus any admitted
    directive or environment segment - and not every segment the project
    owns. `None` for a lineage generated before the catalogue was recorded,
    which the callers treat as the previous, project-wide rule.
    """
    run = _lineage_run(session, project_id=project_id, version=version)
    recorded = (run.input_summary or {}).get(CATALOGUE_KEY) if run is not None else None
    if not isinstance(recorded, list):
        return None
    return frozenset(str(segment_id) for segment_id in recorded)


def suite_citable_ids(
    session: Session, *, project_id: uuid.UUID, version: TestCaseVersion
) -> frozenset[str]:
    """What an edit or approval of this lineage may cite (R-17).

    The generation catalogue, limited to segments the project still has; the
    project's whole segment set for a lineage with no recorded catalogue. The
    same rule set generation itself is held to, so a human edit cannot add a
    citation the generator was not allowed to make.
    """
    from app.flow.scope import allowed_segment_ids

    live = allowed_segment_ids(session, project_id)
    catalogue = generation_catalogue(session, project_id=project_id, version=version)
    return live if catalogue is None else live & catalogue


def pinned_flow(session: Session, *, project_id: uuid.UUID, version: TestCaseVersion) -> PinnedFlow:
    """The flow version `version` — or the version it descends from — was built against.

    Walks the suite's lineage until it finds a version with a generation run,
    then loads that run's flow version. Every lookup is project-scoped, so a
    lineage cannot lead out of the project and another project's flow can never
    be returned.

    Raises `NotFoundError` when no ancestor has a generation run, or when the
    flow version it names no longer exists — both mean "this suite cannot be
    validated against the flow it was written for", which is a refusal, never
    a silent fallback to whatever is approved now.
    """
    seen: set[uuid.UUID] = set()
    current: TestCaseVersion | None = version

    while current is not None and current.id not in seen:
        seen.add(current.id)
        run = _generating_run(session, current.id)
        raw = (run.input_summary or {}).get(FLOW_VERSION_KEY) if run else None
        if raw:
            flow_version = session.execute(
                sa.select(FlowVersion).where(
                    FlowVersion.id == uuid.UUID(str(raw)),
                    FlowVersion.project_id == project_id,
                )
            ).scalar_one_or_none()
            if flow_version is None:
                raise NotFoundError(
                    f"test suite version {version.version_no} names flow version "
                    f"{raw}, which this project no longer has"
                )
            return PinnedFlow(
                flow=Flow.model_validate(flow_version.artifact),
                version_id=flow_version.id,
                version_no=flow_version.version_no,
            )

        if current.parent_version_id is None:
            break
        current = session.execute(
            sa.select(TestCaseVersion).where(
                TestCaseVersion.id == current.parent_version_id,
                TestCaseVersion.project_id == project_id,
            )
        ).scalar_one_or_none()

    raise NotFoundError(
        f"test suite version {version.version_no} is not linked to a flow version; "
        "no generation run was found for it or any version it descends from"
    )
