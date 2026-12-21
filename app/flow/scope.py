"""Project scope for the flow services (M4).

Two lookups both human-review services need before they may act: the project
must exist, and the segment IDs it owns are what any citation in its flow may
point at.

They live in their own module rather than on one of the services so that the
other does not have to import a sibling service — or, worse, repeat the query.
"""

import dataclasses
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import CompletenessError, NotFoundError
from app.flow.completeness import CompletenessProblem, SourceEvidence, check_completeness
from app.models.artifact import FlowVersion
from app.models.document import Document, SourceSegment
from app.models.processing import ProcessingRun
from app.models.project import Project
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment as SourceSegmentSchema


def require_project(session: Session, project_id: uuid.UUID) -> Project:
    """The project, or `NotFoundError` for the endpoint to map onto a 404."""
    project = session.get(Project, project_id)
    if project is None:
        raise NotFoundError(f"project {project_id} does not exist")
    return project


def allowed_segment_ids(session: Session, project_id: uuid.UUID) -> frozenset[str]:
    """Every segment ID this project owns.

    The same set M3 validates generated flows against, so a human edit — or an
    approval of an already-stored flow — may cite exactly what the AI could
    have cited, and no more.
    """
    return frozenset(
        session.execute(
            sa.select(SourceSegment.segment_id)
            .join(Document, Document.id == SourceSegment.document_id)
            .where(Document.project_id == project_id)
        ).scalars()
    )


def generation_documents(
    session: Session, *, project_id: uuid.UUID, version: FlowVersion
) -> list[uuid.UUID] | None:
    """The documents the generation run of `version`'s lineage read, if recorded.

    Walks back through parent versions to the nearest one a run produced. A
    flow reconstructed from one capture must not be judged against another
    capture the project also holds. `None` when no run in the lineage
    recorded its scope: the whole project is then the scope.
    """
    seen: set[uuid.UUID] = set()
    current: FlowVersion | None = version
    while current is not None and current.id not in seen:
        seen.add(current.id)
        summary = session.execute(
            sa.select(ProcessingRun.input_summary)
            .where(
                ProcessingRun.flow_version_id == current.id,
                ProcessingRun.project_id == project_id,
            )
            .order_by(ProcessingRun.created_at.desc(), ProcessingRun.id.desc())
            .limit(1)
        ).scalar_one_or_none()
        ids = (summary or {}).get("document_ids")
        if isinstance(ids, list) and ids:
            try:
                return [uuid.UUID(str(i)) for i in ids]
            except ValueError:
                return None
        if current.parent_version_id is None:
            return None
        current = session.get(FlowVersion, current.parent_version_id)
    return None


def segment_payload(row: SourceSegment) -> SourceSegmentSchema:
    """ORM row -> the pure `SourceSegment` contract the flow layers take.

    The one conversion: `app.flow.service` uses it to build the AI path's
    evidence, and `project_evidence` uses it for the human path, so the two
    can never read the same segment differently.
    """
    return SourceSegmentSchema.model_validate(
        {
            "segment_id": row.segment_id,
            "text": row.text,
            "source_type": row.source_type.value,
            "ordinal": row.ordinal,
            "page": row.page,
            "start_time": row.start_time,
            "end_time": row.end_time,
            "metadata": row.metadata_,
        }
    )


def project_evidence(
    session: Session,
    project_id: uuid.UUID,
    *,
    version: FlowVersion | None = None,
) -> SourceEvidence:
    """What the source material records, for the completeness guard.

    Built exactly as the AI path builds it (`_LoadedScope.evidence`): from
    segment metadata only, in the same reading order. Empty for prose sources,
    which then make no demands. Given `version`, limited to the documents its
    lineage was generated from.
    """
    query = (
        sa.select(SourceSegment)
        .join(Document, Document.id == SourceSegment.document_id)
        .where(Document.project_id == project_id)
    )
    if version is not None:
        documents = generation_documents(session, project_id=project_id, version=version)
        if documents is not None:
            query = query.where(Document.id.in_(documents))
    rows = session.execute(
        query.order_by(Document.created_at, Document.id, SourceSegment.ordinal)
    ).scalars()
    return SourceEvidence.from_segments([segment_payload(row) for row in rows])


def _problem_key(problem: CompletenessProblem) -> tuple[str, tuple[str, ...], str | None]:
    # Not the path: an edit that reorders screens moves every path without
    # changing what is or is not represented.
    return (problem.kind.value, problem.segment_ids, problem.screen_key)


def require_complete(
    flow: Flow,
    evidence: SourceEvidence,
    *,
    parent: Flow | None = None,
) -> None:
    """Raise `CompletenessError` when the flow leaves evidence unrepresented.

    The AI path's own guard and error (R-R9), so a human edit or approval is
    refused in the same shape a generated flow is. Given `parent`, only
    problems the parent did not already have count: an edit must not make the
    flow less complete, but it is not blocked by gaps it inherited and did not
    touch. Approval passes no parent: approving asserts the whole flow is good.
    """
    report = check_completeness(flow.screens, evidence, navigation=flow.navigation)
    problems = list(report.problems)
    if parent is not None and problems:
        before = check_completeness(parent.screens, evidence, navigation=parent.navigation)
        inherited = {_problem_key(p) for p in before.problems}
        problems = [p for p in problems if _problem_key(p) not in inherited]
    if not problems:
        return
    report = dataclasses.replace(report, ok=False, problems=problems)
    raise CompletenessError(
        "the flow leaves recorded source observations unrepresented",
        details=report.to_details(),
        problems=report.problem_lines(),
    )
