"""A project whose approved suite really has execution-ready cases.

The M5/M6 fixtures seed a prose project: five PDF segments, no recorded URL
and no recorded controls, so Phase 2 converts nothing to a runner case and
there is nothing to execute. Testing execution needs the other shape - a
walkthrough capture - and the one to hand is the real DemoBlaze project in
`tests/fixtures/`.

So this seeds that project directly: its capture segments, the flow version it
reconstructed, the suite version it generated, the generation run that pins the
two together, and a human approval. Every row is the shape the pipeline writes,
because the point is to exercise the real loaders - `approved_suite` resolving
the pin, `_pinned_flow`, `_segments` - rather than a stand-in.

Offline: no provider, no browser, no HTTP. Just rows.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.models.approval import ApprovalRecord
from app.models.artifact import FlowVersion, TestCaseVersion
from app.models.document import Document, SourceSegment
from app.models.enums import (
    ApprovalAction,
    ArtifactOrigin,
    ArtifactType,
    ProcessingRunStatus,
    ProjectStatus,
    SourceType,
)
from app.models.processing import ProcessingRun
from app.models.project import Project
from app.models.website import Website
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SEMANTIC = FIXTURES / "phase2_semantic_mapping"
CAPTURE = FIXTURES / "walkthrough_omitted_controls" / "segments.json"

__all__ = ["ExecutionSeed", "seed_executable_project"]


@dataclass(frozen=True)
class ExecutionSeed:
    """A seeded, approved, executable project."""

    project_id: uuid.UUID
    suite_version_id: uuid.UUID
    suite_version_no: int
    flow_version_id: uuid.UUID
    flow_version_no: int
    flow: Flow
    suite: TestSuite


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _remap(payload: Any, prefix: str) -> Any:
    """Every fixture segment ID rewritten to a fresh document prefix.

    Textual, over the serialised form: a canonical ID is
    `seg_<6 hex>_<4 digits>`, so replacing the document half keeps every ID
    valid and keeps the artifacts citing the segments they came with.
    """
    return json.loads(json.dumps(payload).replace(_FIXTURE_PREFIX, prefix))


#: The document prefix the exported fixtures carry. Remapped per seed so two
#: seeded projects can coexist: `source_segments.segment_id` is globally
#: unique, which is what lets an artifact cite a segment by that ID alone.
_FIXTURE_PREFIX = "seg_147cb9_"


def seed_executable_project(
    session: Session,
    *,
    name: str | None = None,
    inspection_only: bool = False,
) -> ExecutionSeed:
    """The real walkthrough project, as the pipeline would have left it.

    `inspection_only` rewrites every case as an inspection with nothing
    quotable - the shape Phase 2 converts to no runner case at all - for a
    test that needs an approved suite with nothing executable. The rewrite
    happens *before* the version row is written, because the row is immutable
    once stored and that is the guarantee these tests are here to check.
    """
    prefix = f"seg_{uuid.uuid4().hex[:6]}_"
    flow_data = _remap(_load(SEMANTIC / "flow.json"), prefix)
    suite_data = _remap(_load(SEMANTIC / "suite.json"), prefix)
    segments = _remap(_load(CAPTURE), prefix)
    if inspection_only:
        suite_data["qa"] = [
            {
                **case,
                "steps": [{"action": "Observe the page", "step_number": 1}],
                "expected_result": "The page looks right",
                "expected_results": ["The page looks right"],
                "assertions": [],
            }
            for case in suite_data["qa"]
        ]
    flow = Flow.model_validate(flow_data)
    suite = TestSuite.model_validate(suite_data)

    website = Website(
        id=uuid.uuid4(),
        name=f"DemoBlaze {uuid.uuid4().hex[:6]}",
        base_url="https://www.demoblaze.com/",
    )
    project = Project(
        id=uuid.uuid4(),
        website_id=website.id,
        name=name or f"walkthrough-{uuid.uuid4().hex[:8]}",
        status=ProjectStatus.TESTS_APPROVED,
    )
    document = Document(
        id=uuid.uuid4(),
        project_id=project.id,
        filename="www.demoblaze.com.walkthrough.json",
        source_type=SourceType.HTML,
        storage_path="inline://walkthrough/www.demoblaze.com.walkthrough.json",
        metadata_={"adapter": "walkthrough", "input_format": "walkthrough"},
    )
    session.add_all([website, project, document])
    session.flush()

    for row in segments:
        session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=row["segment_id"],
                text=row["text"],
                source_type=SourceType.HTML,
                ordinal=row["ordinal"],
                metadata_=row["metadata"],
            )
        )

    flow_version = FlowVersion(
        id=uuid.uuid4(),
        project_id=project.id,
        version_no=1,
        origin=ArtifactOrigin.AI_GENERATED,
        artifact=flow.model_dump(mode="json"),
        created_by="ai:fake-model-1",
        is_current=True,
    )
    suite_version = TestCaseVersion(
        id=uuid.uuid4(),
        project_id=project.id,
        version_no=1,
        origin=ArtifactOrigin.AI_GENERATED,
        artifact=suite.model_dump(mode="json"),
        created_by="ai:fake-model-1",
        is_current=True,
    )
    session.add_all([flow_version, suite_version])
    session.flush()

    # The generation run is what pins the suite to the flow: `app.testgen.
    # flow_pin` reads `input_summary["flow_version_id"]` back, so a seeded
    # suite without this row would not resolve a pinned flow.
    session.add(
        ProcessingRun(
            id=uuid.uuid4(),
            project_id=project.id,
            status=ProcessingRunStatus.SUCCEEDED,
            test_case_version_id=suite_version.id,
            input_summary={
                "stage": "test_generation",
                "flow_version_id": str(flow_version.id),
            },
        )
    )
    # The flow was approved before tests were generated from it, as the
    # pipeline requires; execution, like export, needs that approval live.
    session.add(
        ApprovalRecord(
            id=uuid.uuid4(),
            project_id=project.id,
            artifact_type=ArtifactType.FLOW,
            artifact_version_id=flow_version.id,
            action=ApprovalAction.APPROVED,
            actor="human:qa-lead",
            comment="flow approved",
            created_at=sa.func.clock_timestamp(),
        )
    )
    session.add(
        ApprovalRecord(
            id=uuid.uuid4(),
            project_id=project.id,
            artifact_type=ArtifactType.TEST_CASES,
            artifact_version_id=suite_version.id,
            action=ApprovalAction.APPROVED,
            actor="human:qa-lead",
            comment="approved for execution",
            created_at=sa.func.clock_timestamp(),
        )
    )
    session.flush()

    return ExecutionSeed(
        project_id=project.id,
        suite_version_id=suite_version.id,
        suite_version_no=1,
        flow_version_id=flow_version.id,
        flow_version_no=1,
        flow=flow,
        suite=suite,
    )
