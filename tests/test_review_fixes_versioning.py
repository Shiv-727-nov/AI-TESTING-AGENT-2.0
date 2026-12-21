"""Concurrent writes to one project's versions queue and conflict cleanly (R-14, R-18).

Uses committed rows and two real connections, because the point is what
two transactions do to each other.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy.orm import Session, sessionmaker

from app.artifacts.versioning import append_version
from app.core.errors import VersionConflictError
from app.models import Project, Website
from app.models.artifact import FlowVersion
from app.models.enums import ArtifactOrigin, ProjectStatus


class _Artifact(BaseModel):
    n: int


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture
def project(factory: sessionmaker[Session]) -> Iterator[uuid.UUID]:
    marker = f"r14 {uuid.uuid4().hex[:8]}"
    with factory() as session:
        row = Project(
            website=Website(name=marker, base_url="https://e.test"),
            name="r14",
            status=ProjectStatus.FLOW_REVIEW,
        )
        session.add(row)
        session.flush()
        append_version(
            session,
            FlowVersion,
            project_id=row.id,
            artifact=_Artifact(n=1),
            origin=ArtifactOrigin.AI_GENERATED,
            created_by="ai:test",
        )
        session.commit()
        project_id = row.id
    try:
        yield project_id
    finally:
        with factory() as session:
            session.execute(sa.delete(FlowVersion).where(FlowVersion.project_id == project_id))
            session.execute(sa.delete(Project).where(Project.id == project_id))
            session.execute(sa.delete(Website).where(Website.name == marker))
            session.commit()


def _edit(factory: sessionmaker[Session], project_id: uuid.UUID, n: int, base: int | None):
    with factory() as session:
        version = append_version(
            session,
            FlowVersion,
            project_id=project_id,
            artifact=_Artifact(n=n),
            origin=ArtifactOrigin.HUMAN_EDITED,
            created_by="human:test",
            base_version_no=base,
        )
        session.commit()
        return version.version_no


def test_two_edits_of_the_same_version_one_wins_one_gets_409(
    factory: sessionmaker[Session], project: uuid.UUID
) -> None:
    outcomes: list[object] = []
    first = factory()
    # Edit A takes the lock and holds it, uncommitted.
    append_version(
        first,
        FlowVersion,
        project_id=project,
        artifact=_Artifact(n=2),
        origin=ArtifactOrigin.HUMAN_EDITED,
        created_by="human:a",
        base_version_no=1,
    )

    def edit_b() -> None:
        try:
            outcomes.append(_edit(factory, project, 3, base=1))
        except VersionConflictError as exc:
            outcomes.append(exc)

    worker = threading.Thread(target=edit_b)
    worker.start()
    worker.join(timeout=1)
    assert worker.is_alive(), "edit B waits for edit A's lock instead of racing it"

    first.commit()
    first.close()
    worker.join(timeout=10)

    assert len(outcomes) == 1 and isinstance(outcomes[0], VersionConflictError)
    with factory() as session:
        numbers = sorted(
            session.execute(
                sa.select(FlowVersion.version_no).where(FlowVersion.project_id == project)
            ).scalars()
        )
    assert numbers == [1, 2], "no version was lost and none was duplicated"


def test_a_generation_chains_after_a_concurrent_edit(
    factory: sessionmaker[Session], project: uuid.UUID
) -> None:
    assert _edit(factory, project, 2, base=1) == 2
    # A generation has no base: it is kept, as version 3, rather than discarded.
    assert _edit(factory, project, 3, base=None) == 3


# --- R-19: formula-looking values are exported as typed, with nothing added ---------


@pytest.mark.parametrize("value", ["=1+1", "-1", "+91 98765 43210", "@user", '=HYPERLINK("x")'])
def test_formula_looking_values_round_trip_exactly(tmp_path, value: str) -> None:
    from openpyxl import Workbook, load_workbook

    from app.testgen.export import _write_row

    book = Workbook()
    _write_row(book.active, [value])
    path = tmp_path / "x.xlsx"
    book.save(path)

    cell = load_workbook(path).active.cell(row=2, column=1)
    assert cell.value == value, "exactly what was written, no apostrophe added"
    assert cell.data_type == "s", "text, never a formula"
    assert cell.quotePrefix is True
