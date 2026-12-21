"""`projects.status` for the review stages, derived from the approvals that stand.

Flow and suite approvals both change what a project's status should say, and a
rejection can *withdraw* an earlier approval. Moving the status by a fixed
step per verdict drifted: rejecting a newer suite while an older approval
still stood marked the project "in review" though it was still exportable,
and withdrawing a flow approval left a project "tests approved" with nothing
it could export. So the status is recomputed from the same answers the export
gate uses, after every verdict.

A project whose generation is in flight is left alone: that state belongs to
the pipeline, and its recovery depends on it.
"""

from __future__ import annotations

import uuid

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, VersionConflictError
from app.models.enums import ProjectStatus
from app.models.project import Project

#: States the pipeline owns while a generation is in flight. Flow-generation
#: recovery (`app.flow.checkpoints`) finds stuck runs by `FLOW_GENERATING`, so a
#: verdict recorded meanwhile must not overwrite it.
_PIPELINE_BUSY = frozenset({ProjectStatus.FLOW_GENERATING, ProjectStatus.TESTS_GENERATING})


def derived_status(session: Session, project_id: uuid.UUID) -> ProjectStatus:
    """What the approvals on record say this project's review status is."""
    from app.flow.approval_service import FlowApprovalService
    from app.testgen.approval_service import TestSuiteApprovalService
    from app.testgen.versioning import current_version

    try:
        TestSuiteApprovalService().approved_suite(
            session, project_id=project_id, require_live_flow=True
        )
        return ProjectStatus.TESTS_APPROVED
    # A stored artifact that no longer parses is "not approved" here: the
    # status is bookkeeping, and must never block the verdict being recorded.
    except (NotFoundError, VersionConflictError, ValidationError):
        pass

    try:
        flow = FlowApprovalService().approved_flow(session, project_id=project_id)
    except (NotFoundError, ValidationError):
        return ProjectStatus.FLOW_REVIEW

    suite = current_version(session, project_id)
    if suite is not None:
        from app.testgen.flow_pin import pinned_flow

        try:
            if pinned_flow(session, project_id=project_id, version=suite).version_id == flow.id:
                return ProjectStatus.TESTS_REVIEW
        except (NotFoundError, ValidationError):
            pass
    return ProjectStatus.FLOW_APPROVED


def refresh_project_status(session: Session, project_id: uuid.UUID) -> None:
    """Bring `projects.status` in line with the approvals; flush first.

    `EXPORTED` is kept while the suite approval behind it still stands.
    """
    project = session.get(Project, project_id)
    if project is None or project.status in _PIPELINE_BUSY:
        return
    status = derived_status(session, project_id)
    if project.status is ProjectStatus.EXPORTED and status is ProjectStatus.TESTS_APPROVED:
        return
    project.status = status
