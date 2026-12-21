"""Generic artifact versioning core tests (M5.1).

DB-backed: they run against the throwaway `<database>_test` database and roll
back after every test (see `tests/conftest.py`). No provider, no network, no
API key — versioning is decided by rules, not by a model.

**Deliberately driven through `test_case_versions`, not `flow_versions`.** The
point of the extraction is that `app.artifacts.versioning` owns the append-only
rules without knowing which artifact they apply to, and the only way to prove
that is to exercise it on a different table with a different artifact contract.
`test_case_versions` already exists with full structural parity (M1), so this
needs no migration and adds no test-generation code.

`TestCaseVersion` is imported under an alias: pytest would otherwise try to
collect a class whose name begins with `Test`.
"""

import uuid
from datetime import datetime

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.artifacts.traceability import Origin
from app.artifacts.versioning import (
    append_version,
    current_version,
    get_version,
    require_current_version,
    version_fields,
    version_summary,
)
from app.core.errors import NotFoundError, VersionConflictError
from app.models.artifact import FlowVersion
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.models.project import Project
from app.models.website import Website
from app.schemas.common import ContractModel
from app.schemas.testing import TestSuite
from tests.factories import valid_suite_data

#: Names the artifact in the core's messages, the way `app.flow.versioning`
#: passes "flow".
LABEL = "test suite"


class SuiteVersionSummary(ContractModel):
    """A caller-owned summary contract, standing in for what M5.2 will define.

    Defined here on purpose: it proves `version_summary` projects a row onto
    *any* contract with the shared fields plus its own counts, without M5.1
    shipping a test-suite wire schema.
    """

    id: uuid.UUID
    version_no: int
    parent_version_id: uuid.UUID | None
    origin: Origin
    is_current: bool
    created_by: str
    created_at: datetime
    qa_count: int
    developer_count: int


def summarize_suite(suite: TestSuite) -> dict[str, int]:
    return {"qa_count": len(suite.qa), "developer_count": len(suite.developer)}


UNCOUNTABLE = {"qa_count": 0, "developer_count": 0}


def suite() -> TestSuite:
    return TestSuite.model_validate(valid_suite_data())


def other_suite() -> TestSuite:
    """A second, smaller artifact, so a version's content is distinguishable."""
    data = valid_suite_data()
    return TestSuite.model_validate({"qa": data["qa"][:1]})


def make_project(session: Session, name: str = "Another scope") -> uuid.UUID:
    website = Website(name=f"Site {uuid.uuid4().hex[:8]}", base_url="https://example.test")
    project = Project(website=website, name=name)
    session.add(project)
    session.flush()
    return project.id


def append(
    session: Session,
    project_id: uuid.UUID,
    artifact: TestSuite | None = None,
    *,
    origin: ArtifactOrigin = ArtifactOrigin.AI_GENERATED,
    created_by: str = "ai:fake-model-1",
) -> SuiteVersionRow:
    return append_version(
        session,
        SuiteVersionRow,
        project_id=project_id,
        artifact=artifact if artifact is not None else suite(),
        origin=origin,
        created_by=created_by,
    )


def rows_for(session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        session.execute(
            sa.select(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
            .order_by(SuiteVersionRow.version_no)
        ).scalars()
    )


# --- append and promote --------------------------------------------------------------


def test_the_first_version_is_numbered_one_and_promoted(
    db_session: Session, project_id: uuid.UUID
) -> None:
    version = append(db_session, project_id)
    assert version.version_no == 1
    assert version.is_current is True
    assert version.parent_version_id is None


def test_append_stores_exactly_the_contract_dump(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The stored artifact is read back through a contract that forbids extra
    keys, so it must be the dump and nothing else."""
    written = suite()
    version = append(db_session, project_id, written)
    assert version.artifact == written.model_dump(mode="json")
    assert TestSuite.model_validate(version.artifact) == written


def test_append_records_the_origin_and_actor(db_session: Session, project_id: uuid.UUID) -> None:
    version = append(
        db_session, project_id, origin=ArtifactOrigin.HUMAN_EDITED, created_by="reviewer@x.test"
    )
    assert version.origin is ArtifactOrigin.HUMAN_EDITED
    assert version.created_by == "reviewer@x.test"


def test_append_flushes_so_the_row_has_an_identity(
    db_session: Session, project_id: uuid.UUID
) -> None:
    version = append(db_session, project_id)
    assert version.id is not None
    assert version not in db_session.new


def test_append_does_not_commit(
    db_session: Session, db_engine: sa.Engine, project_id: uuid.UUID
) -> None:
    """The caller owns the transaction, so a failed unit of work leaves nothing
    behind. Checked from an independent connection, which can only see
    committed rows."""
    append(db_session, project_id)
    with db_engine.connect() as outside:
        visible = outside.execute(
            sa.select(sa.func.count())
            .select_from(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
        ).scalar()
    assert visible == 0


# --- lineage -------------------------------------------------------------------------


def test_the_second_version_chains_to_the_first(db_session: Session, project_id: uuid.UUID) -> None:
    first = append(db_session, project_id)
    second = append(db_session, project_id, other_suite())
    assert second.version_no == 2
    assert second.parent_version_id == first.id


def test_promoting_demotes_the_previous_current_row(
    db_session: Session, project_id: uuid.UUID
) -> None:
    first = append(db_session, project_id)
    append(db_session, project_id, other_suite())
    db_session.refresh(first)
    assert first.is_current is False


def test_exactly_one_version_is_current(db_session: Session, project_id: uuid.UUID) -> None:
    """The partial unique index permits no more; the clear-then-promote order
    is what keeps the insert legal."""
    for _ in range(4):
        append(db_session, project_id, other_suite())
    assert [row.is_current for row in rows_for(db_session, project_id)] == [
        False,
        False,
        False,
        True,
    ]


def test_lineage_is_a_chain(db_session: Session, project_id: uuid.UUID) -> None:
    versions = [append(db_session, project_id, other_suite()) for _ in range(3)]
    parents = [row.parent_version_id for row in rows_for(db_session, project_id)]
    assert parents == [None, versions[0].id, versions[1].id]


def test_version_numbers_are_per_project(db_session: Session, project_id: uuid.UUID) -> None:
    append(db_session, project_id)
    append(db_session, project_id, other_suite())
    other = make_project(db_session)
    first_elsewhere = append(db_session, other)
    assert first_elsewhere.version_no == 1
    assert first_elsewhere.parent_version_id is None


def test_another_projects_current_version_is_untouched(
    db_session: Session, project_id: uuid.UUID
) -> None:
    mine = append(db_session, project_id)
    other = make_project(db_session)
    append(db_session, other)
    db_session.refresh(mine)
    assert mine.is_current is True


# --- lookups -------------------------------------------------------------------------


def test_current_version_is_none_before_anything_is_written(
    db_session: Session, project_id: uuid.UUID
) -> None:
    assert current_version(db_session, SuiteVersionRow, project_id) is None


def test_current_version_returns_the_promoted_row(
    db_session: Session, project_id: uuid.UUID
) -> None:
    append(db_session, project_id)
    second = append(db_session, project_id, other_suite())
    assert current_version(db_session, SuiteVersionRow, project_id) is second


def test_get_version_resolves_by_number(db_session: Session, project_id: uuid.UUID) -> None:
    first = append(db_session, project_id)
    append(db_session, project_id, other_suite())
    assert get_version(db_session, SuiteVersionRow, project_id, 1) is first


def test_get_version_is_project_scoped(db_session: Session, project_id: uuid.UUID) -> None:
    """Another project's version 1 must never be reachable by number alone."""
    append(db_session, project_id)
    other = make_project(db_session)
    assert get_version(db_session, SuiteVersionRow, other, 1) is None


def test_get_version_is_none_for_an_unknown_number(
    db_session: Session, project_id: uuid.UUID
) -> None:
    append(db_session, project_id)
    assert get_version(db_session, SuiteVersionRow, project_id, 99) is None


# --- require_current_version ----------------------------------------------------------


def test_require_current_version_returns_the_current_row(
    db_session: Session, project_id: uuid.UUID
) -> None:
    version = append(db_session, project_id)
    assert (
        require_current_version(db_session, SuiteVersionRow, project_id, 1, label=LABEL) is version
    )


def test_require_current_version_reports_a_missing_version_as_not_found(
    db_session: Session, project_id: uuid.UUID
) -> None:
    append(db_session, project_id)
    with pytest.raises(NotFoundError) as exc:
        require_current_version(db_session, SuiteVersionRow, project_id, 99, label=LABEL)
    assert exc.value.message == f"project {project_id} has no test suite version 99"


def test_another_projects_version_is_reported_as_missing_not_acted_on(
    db_session: Session, project_id: uuid.UUID
) -> None:
    append(db_session, project_id)
    other = make_project(db_session)
    with pytest.raises(NotFoundError):
        require_current_version(db_session, SuiteVersionRow, other, 1, label=LABEL)


def test_require_current_version_rejects_a_superseded_version(
    db_session: Session, project_id: uuid.UUID
) -> None:
    append(db_session, project_id)
    append(db_session, project_id, other_suite())
    with pytest.raises(VersionConflictError) as exc:
        require_current_version(db_session, SuiteVersionRow, project_id, 1, label=LABEL)
    assert exc.value.message == "test suite version 1 is no longer the current version"
    assert exc.value.details == {"version_no": 1, "current_version_no": 2}


def test_the_conflict_names_the_callers_own_request_field(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Each endpoint's 409 payload speaks the language of its own request."""
    append(db_session, project_id)
    append(db_session, project_id, other_suite())
    with pytest.raises(VersionConflictError) as exc:
        require_current_version(
            db_session, SuiteVersionRow, project_id, 1, field="base_version_no", label=LABEL
        )
    assert exc.value.details == {"base_version_no": 1, "current_version_no": 2}


def test_the_default_label_names_no_particular_artifact(
    db_session: Session, project_id: uuid.UUID
) -> None:
    with pytest.raises(NotFoundError, match="has no artifact version 1"):
        require_current_version(db_session, SuiteVersionRow, project_id, 1)


# --- summaries ------------------------------------------------------------------------


def test_version_fields_are_the_shared_columns(db_session: Session, project_id: uuid.UUID) -> None:
    version = append(db_session, project_id)
    fields = version_fields(version)
    assert set(fields) == {
        "id",
        "version_no",
        "parent_version_id",
        "origin",
        "is_current",
        "created_by",
        "created_at",
    }
    assert fields["version_no"] == 1


def test_version_fields_converts_origin_to_the_pure_mirror(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A summary contract must never have to import the ORM enum."""
    version = append(db_session, project_id, origin=ArtifactOrigin.HUMAN_EDITED)
    origin = version_fields(version)["origin"]
    assert origin is Origin.HUMAN_EDITED
    assert not isinstance(origin, ArtifactOrigin)


def test_version_summary_projects_a_row_onto_a_caller_contract(
    db_session: Session, project_id: uuid.UUID
) -> None:
    written = suite()
    version = append(db_session, project_id, written)
    summary = version_summary(
        version,
        written,
        summary_model=SuiteVersionSummary,
        summarize=summarize_suite,
        uncountable=UNCOUNTABLE,
    )
    assert isinstance(summary, SuiteVersionSummary)
    assert (summary.id, summary.version_no, summary.is_current) == (version.id, 1, True)
    assert (summary.qa_count, summary.developer_count) == (2, 1)
    assert summary.origin is Origin.AI_GENERATED


def test_version_summary_falls_back_to_uncountable_for_an_unreadable_artifact(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The case that must survive: recording a reviewer's *rejection* of an
    artifact nothing can parse."""
    version = append(db_session, project_id)
    summary = version_summary(
        version,
        None,
        summary_model=SuiteVersionSummary,
        summarize=summarize_suite,
        uncountable=UNCOUNTABLE,
    )
    assert (summary.qa_count, summary.developer_count) == (0, 0)
    assert summary.version_no == 1


# --- the flow wrapper still behaves identically -----------------------------------------


def flow_of(db_session: Session, project_id: uuid.UUID) -> object:
    from app.flow.versioning import append_version as flow_append
    from tests.flow_fixtures import canonical_flow

    return flow_append(
        db_session,
        project_id=project_id,
        flow=canonical_flow(),
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:fake-model-1",
    )


def test_flow_append_version_still_numbers_and_promotes(
    db_session: Session, project_id: uuid.UUID
) -> None:
    from app.flow.versioning import current_version as flow_current

    first = flow_of(db_session, project_id)
    second = flow_of(db_session, project_id)
    assert (second.version_no, second.parent_version_id) == (2, first.id)  # type: ignore[attr-defined]
    assert flow_current(db_session, project_id) is second


def test_flow_append_version_writes_the_flow_table_not_the_suite_table(
    db_session: Session, project_id: uuid.UUID
) -> None:
    flow_of(db_session, project_id)
    assert (
        db_session.execute(
            sa.select(sa.func.count())
            .select_from(FlowVersion)
            .where(FlowVersion.project_id == project_id)
        ).scalar()
        == 1
    )
    assert rows_for(db_session, project_id) == []


def test_flow_require_current_version_keeps_its_historical_messages(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """M3/M4 wording, unchanged: these reach a 404 detail and a 409 payload."""
    from app.flow.versioning import require_current_version as flow_require

    flow_of(db_session, project_id)
    with pytest.raises(NotFoundError) as missing:
        flow_require(db_session, project_id, 99)
    assert missing.value.message == f"project {project_id} has no flow version 99"

    flow_of(db_session, project_id)
    with pytest.raises(VersionConflictError) as stale:
        flow_require(db_session, project_id, 1, field="base_version_no")
    assert stale.value.message == "flow version 1 is no longer the current version"
    assert stale.value.details == {"base_version_no": 1, "current_version_no": 2}


def test_flow_version_summary_still_counts_the_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    from app.flow.versioning import version_summary as flow_summary
    from tests.flow_fixtures import DISTINCT_CITED, canonical_flow

    version = flow_of(db_session, project_id)
    summary = flow_summary(version, canonical_flow())  # type: ignore[arg-type]
    assert (summary.screen_count, summary.rule_count) == (2, 2)
    assert summary.cited_segment_count == DISTINCT_CITED
    assert summary.origin is Origin.AI_GENERATED


def test_flow_version_summary_survives_an_unreadable_artifact(
    db_session: Session, project_id: uuid.UUID
) -> None:
    from app.flow.versioning import version_summary as flow_summary

    version = flow_of(db_session, project_id)
    summary = flow_summary(version, None)  # type: ignore[arg-type]
    assert (summary.screen_count, summary.rule_count, summary.cited_segment_count) == (0, 0, 0)
