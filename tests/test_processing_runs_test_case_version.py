"""`processing_runs.test_case_version_id` (M5, step 2).

`docs/ARCHITECTURE.md` -> Deferred recorded the gap this closes: "`processing_runs`
records `flow_version_id` only, so a test-generation run cannot yet record the
artifact it produced".

The migration is strictly additive, and "additive" is the claim worth testing,
not just "the column exists": a nullable column with no server default, a
foreign key that actually constrains, an index matching the flow side's, and
**no change to how a flow-reconstruction run behaves** — which is the part that
would break M3 if it were wrong.

Runs against the migrated test database, so these assertions are about the
schema Alembic produced, not about the ORM's opinion of it. Skips without
PostgreSQL. No provider, no key.
"""

import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.models import FlowVersion, ProcessingRun, Project, Website
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin, ProcessingRunStatus
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from tests.factories import valid_flow_data, valid_suite_data

pytestmark = pytest.mark.usefixtures("db_session")

COLUMN = "test_case_version_id"
TABLE = "processing_runs"


@pytest.fixture
def project_id(db_session: Session) -> uuid.UUID:
    website = Website(name=f"Site {uuid.uuid4().hex[:8]}", base_url="https://example.test")
    project = Project(website=website, name="Checkout and Payment")
    db_session.add(project)
    db_session.flush()
    return project.id


def suite_version(db_session: Session, project_id: uuid.UUID) -> SuiteVersionRow:
    row = SuiteVersionRow(
        project_id=project_id,
        version_no=1,
        origin=ArtifactOrigin.AI_GENERATED,
        artifact=TestSuite.model_validate(valid_suite_data()).model_dump(mode="json"),
        created_by="ai:fake-model-1",
        is_current=True,
    )
    db_session.add(row)
    db_session.flush()
    return row


def flow_version(db_session: Session, project_id: uuid.UUID) -> FlowVersion:
    row = FlowVersion(
        project_id=project_id,
        version_no=1,
        origin=ArtifactOrigin.AI_GENERATED,
        artifact=Flow.model_validate(valid_flow_data()).model_dump(mode="json"),
        created_by="ai:fake-model-1",
        is_current=True,
    )
    db_session.add(row)
    db_session.flush()
    return row


# --- the schema the migration produced --------------------------------------------


def test_the_column_exists_and_is_nullable(db_session: Session) -> None:
    row = db_session.execute(
        sa.text(
            "SELECT data_type, is_nullable, column_default "
            "FROM information_schema.columns "
            "WHERE table_name = :t AND column_name = :c"
        ),
        {"t": TABLE, "c": COLUMN},
    ).one()

    assert row.data_type == "uuid"
    assert row.is_nullable == "YES"
    # No server default: every existing row, and every flow run, reads NULL
    # without a backfill.
    assert row.column_default is None


def test_the_foreign_key_points_at_test_case_versions(db_session: Session) -> None:
    row = db_session.execute(
        sa.text(
            """
            SELECT tc.constraint_name, ccu.table_name AS referred_table,
                   ccu.column_name AS referred_column
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON kcu.constraint_name = tc.constraint_name
            JOIN information_schema.constraint_column_usage ccu
              ON ccu.constraint_name = tc.constraint_name
            WHERE tc.table_name = :t
              AND tc.constraint_type = 'FOREIGN KEY'
              AND kcu.column_name = :c
            """
        ),
        {"t": TABLE, "c": COLUMN},
    ).one()

    assert row.referred_table == "test_case_versions"
    assert row.referred_column == "id"
    assert row.constraint_name == ("fk_processing_runs_test_case_version_id_test_case_versions")


def test_the_index_mirrors_the_flow_sides(db_session: Session) -> None:
    names = set(
        db_session.execute(
            sa.text("SELECT indexname FROM pg_indexes WHERE tablename = :t"),
            {"t": TABLE},
        ).scalars()
    )
    assert "ix_processing_runs_test_case_version_id" in names
    # The one it was modelled on is still there.
    assert "ix_processing_runs_flow_version_id" in names


def test_the_orm_model_and_the_database_agree(db_session: Session) -> None:
    """A column in one and not the other is the drift the docs warn about."""
    db_columns = set(
        db_session.execute(
            sa.text("SELECT column_name FROM information_schema.columns WHERE table_name = :t"),
            {"t": TABLE},
        ).scalars()
    )
    model_columns = {column.name for column in ProcessingRun.__table__.columns}

    assert COLUMN in db_columns
    assert COLUMN in model_columns
    assert model_columns == db_columns


# --- it records what it is for -----------------------------------------------------


def test_a_run_can_record_the_suite_it_produced(db_session: Session, project_id: uuid.UUID) -> None:
    version = suite_version(db_session, project_id)
    run = ProcessingRun(
        project_id=project_id,
        status=ProcessingRunStatus.SUCCEEDED,
        test_case_version_id=version.id,
    )
    db_session.add(run)
    db_session.flush()
    db_session.refresh(run)

    assert run.test_case_version_id == version.id
    assert run.test_case_version is version
    assert run.flow_version_id is None


def test_a_run_may_record_both_artifacts(db_session: Session, project_id: uuid.UUID) -> None:
    """Nothing forbids it, and a future pipeline run may want to name both."""
    flow = flow_version(db_session, project_id)
    suite = suite_version(db_session, project_id)
    run = ProcessingRun(
        project_id=project_id,
        status=ProcessingRunStatus.SUCCEEDED,
        flow_version_id=flow.id,
        test_case_version_id=suite.id,
    )
    db_session.add(run)
    db_session.flush()

    assert (run.flow_version_id, run.test_case_version_id) == (flow.id, suite.id)


def test_a_dangling_suite_reference_is_refused(db_session: Session, project_id: uuid.UUID) -> None:
    """The foreign key constrains, rather than merely documenting intent."""
    savepoint = db_session.begin_nested()
    db_session.add(
        ProcessingRun(
            project_id=project_id,
            status=ProcessingRunStatus.QUEUED,
            test_case_version_id=uuid.uuid4(),
        )
    )
    with pytest.raises(sa.exc.IntegrityError):
        db_session.flush()
    savepoint.rollback()


# --- additive: M3 is unaffected ----------------------------------------------------


def test_a_run_that_names_no_suite_is_valid(db_session: Session, project_id: uuid.UUID) -> None:
    """Which is every run M3 and M4 have ever written."""
    run = ProcessingRun(project_id=project_id, status=ProcessingRunStatus.QUEUED)
    db_session.add(run)
    db_session.flush()
    db_session.refresh(run)

    assert run.test_case_version_id is None
    assert run.test_case_version is None


def test_a_flow_reconstruction_run_still_records_only_its_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    version = flow_version(db_session, project_id)
    run = ProcessingRun(
        project_id=project_id,
        status=ProcessingRunStatus.SUCCEEDED,
        flow_version_id=version.id,
        input_summary={"generation": "single_pass", "segment_count": 150},
    )
    db_session.add(run)
    db_session.flush()
    db_session.refresh(run)

    assert run.flow_version_id == version.id
    assert run.flow_version is version
    # The new column is not something a reconstruction has to think about.
    assert run.test_case_version_id is None


def test_the_flow_version_column_is_untouched(db_session: Session) -> None:
    row = db_session.execute(
        sa.text(
            "SELECT data_type, is_nullable FROM information_schema.columns "
            "WHERE table_name = :t AND column_name = 'flow_version_id'"
        ),
        {"t": TABLE},
    ).one()
    assert (row.data_type, row.is_nullable) == ("uuid", "YES")


def test_the_two_artifact_columns_are_independent(db_session: Session) -> None:
    """No CHECK constraint ties them together, in either direction."""
    checks = set(
        db_session.execute(
            sa.text(
                "SELECT cc.check_clause "
                "FROM information_schema.table_constraints tc "
                "JOIN information_schema.check_constraints cc "
                "  ON cc.constraint_name = tc.constraint_name "
                "WHERE tc.table_name = :t AND tc.constraint_type = 'CHECK'"
            ),
            {"t": TABLE},
        ).scalars()
    )
    assert not [clause for clause in checks if COLUMN in clause and "flow_version" in clause]
