"""`test_case_versions` lineage and promotion through the M5 binding (step 3).

`app.testgen.versioning` is a binding, not an implementation: the promotion
rules are `app.artifacts.versioning`'s and `tests/test_artifacts_versioning.py`
already drives all 31 of them — through `TestCaseVersion`, as it happens, which
is why that file exists. So these tests assert the two things a binding can get
wrong and the core cannot:

* it reaches the right table, with the right label and the right artifact
  contract;
* `flow_versions` and `test_case_versions` do not interfere — independent
  lineages, independent `is_current`.

Needs PostgreSQL (the partial unique index and the append-only trigger are
server-side), and skips without it. No provider, no key.

`TestCaseVersion` is imported under an alias for the reason
`tests/test_artifacts_versioning.py` does it: pytest would otherwise try to
collect the ORM class as a test class.
"""

import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, VersionConflictError
from app.models import Project, Website
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen import versioning as tv
from app.testgen.schemas import TestSuiteVersionSummary, summarize_suite
from tests.factories import valid_flow_data, valid_suite_data

pytestmark = pytest.mark.usefixtures("db_session")


@pytest.fixture
def project_id(db_session: Session) -> uuid.UUID:
    website = Website(name=f"Site {uuid.uuid4().hex[:8]}", base_url="https://example.test")
    project = Project(website=website, name="Checkout and Payment")
    db_session.add(project)
    db_session.flush()
    return project.id


@pytest.fixture
def suite() -> TestSuite:
    return TestSuite.model_validate(valid_suite_data())


@pytest.fixture
def smaller_suite() -> TestSuite:
    """A second artifact, so a version's content is distinguishable."""
    return TestSuite.model_validate({"qa": valid_suite_data()["qa"][:1]})


def append(
    session: Session,
    project_id: uuid.UUID,
    suite: TestSuite,
    *,
    origin: ArtifactOrigin = ArtifactOrigin.AI_GENERATED,
    created_by: str = "ai:fake-model-1",
) -> SuiteVersionRow:
    return tv.append_version(
        session, project_id=project_id, suite=suite, origin=origin, created_by=created_by
    )


# --- the binding reaches the right table ------------------------------------------


def test_append_writes_a_test_case_version_row(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    version = append(db_session, project_id, suite)

    assert isinstance(version, SuiteVersionRow)
    assert version.__tablename__ == "test_case_versions"
    assert version.project_id == project_id
    assert version.version_no == 1
    assert version.parent_version_id is None
    assert version.is_current is True
    assert version.origin is ArtifactOrigin.AI_GENERATED
    assert version.created_by == "ai:fake-model-1"


def test_the_stored_artifact_is_exactly_the_suite_dump(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    """It is read back with `TestSuite.model_validate`, which forbids extra keys."""
    version = append(db_session, project_id, suite)

    assert version.artifact == suite.model_dump(mode="json")
    assert TestSuite.model_validate(version.artifact) == suite


def test_a_suite_with_non_ascii_text_round_trips(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """JSONB is UTF-8: a Hinglish or Tamil case must survive storage intact."""
    data = valid_suite_data()
    data["qa"][0]["title"] = "चेकआउट पेज पर वैध कार्ड स्वीकार होता है"
    data["qa"][0]["expected_result"] = "ஆர்டர் உறுதிப்படுத்தல் பக்கம் காட்டப்படும்"
    stored = TestSuite.model_validate(data)

    version = append(db_session, project_id, stored)
    db_session.expire(version)

    read_back = TestSuite.model_validate(version.artifact)
    assert read_back.qa[0].title == "चेकआउट पेज पर वैध कार्ड स्वीकार होता है"
    assert read_back.qa[0].expected_result == "ஆர்டர் உறுதிப்படுத்தல் பக்கம் காட்டப்படும்"


def test_versions_chain_and_promote(
    db_session: Session,
    project_id: uuid.UUID,
    suite: TestSuite,
    smaller_suite: TestSuite,
) -> None:
    first = append(db_session, project_id, suite)
    second = append(db_session, project_id, smaller_suite, origin=ArtifactOrigin.HUMAN_EDITED)

    db_session.refresh(first)
    assert second.version_no == 2
    assert second.parent_version_id == first.id
    assert second.is_current is True
    assert first.is_current is False


def test_current_version_returns_the_promoted_row(
    db_session: Session,
    project_id: uuid.UUID,
    suite: TestSuite,
    smaller_suite: TestSuite,
) -> None:
    append(db_session, project_id, suite)
    second = append(db_session, project_id, smaller_suite)

    assert tv.current_version(db_session, project_id) is second


def test_current_version_is_none_before_anything_is_written(
    db_session: Session, project_id: uuid.UUID
) -> None:
    assert tv.current_version(db_session, project_id) is None


def test_get_version_resolves_by_number(
    db_session: Session,
    project_id: uuid.UUID,
    suite: TestSuite,
    smaller_suite: TestSuite,
) -> None:
    first = append(db_session, project_id, suite)
    append(db_session, project_id, smaller_suite)

    assert tv.get_version(db_session, project_id, 1) is first
    assert tv.get_version(db_session, project_id, 99) is None


def test_get_version_is_project_scoped(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    """Another project's version is never resolvable by number alone."""
    website = Website(name=f"Other {uuid.uuid4().hex[:8]}", base_url="https://other.test")
    other = Project(website=website, name="Authentication Screens")
    db_session.add(other)
    db_session.flush()

    append(db_session, project_id, suite)
    assert tv.get_version(db_session, other.id, 1) is None


# --- require_current_version, and the label it speaks -----------------------------


def test_require_current_version_returns_the_current_row(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    version = append(db_session, project_id, suite)
    assert tv.require_current_version(db_session, project_id, 1) is version


def test_a_missing_version_is_not_found_and_names_the_test_suite(
    db_session: Session, project_id: uuid.UUID
) -> None:
    with pytest.raises(NotFoundError) as exc:
        tv.require_current_version(db_session, project_id, 1)

    assert "test suite version 1" in exc.value.message
    assert str(project_id) in exc.value.message


def test_a_superseded_version_conflicts_and_names_the_current_one(
    db_session: Session,
    project_id: uuid.UUID,
    suite: TestSuite,
    smaller_suite: TestSuite,
) -> None:
    append(db_session, project_id, suite)
    append(db_session, project_id, smaller_suite)

    with pytest.raises(VersionConflictError) as exc:
        tv.require_current_version(db_session, project_id, 1)

    assert "test suite version 1 is no longer the current version" == exc.value.message
    assert exc.value.details == {"version_no": 1, "current_version_no": 2}


def test_the_conflict_field_name_is_the_callers_own(
    db_session: Session,
    project_id: uuid.UUID,
    suite: TestSuite,
    smaller_suite: TestSuite,
) -> None:
    """So each endpoint's 409 payload speaks the language of its own request."""
    append(db_session, project_id, suite)
    append(db_session, project_id, smaller_suite)

    with pytest.raises(VersionConflictError) as exc:
        tv.require_current_version(db_session, project_id, 1, field="base_version_no")

    assert exc.value.details == {"base_version_no": 1, "current_version_no": 2}


def test_the_label_is_the_one_the_module_declares() -> None:
    assert tv.LABEL == "test suite"


# --- version_summary --------------------------------------------------------------


def test_version_summary_projects_the_row_and_its_counts(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    version = append(db_session, project_id, suite)
    summary = tv.version_summary(version, suite)

    assert isinstance(summary, TestSuiteVersionSummary)
    assert summary.id == version.id
    assert summary.version_no == 1
    assert summary.parent_version_id is None
    assert summary.origin.value == "ai_generated"
    assert summary.is_current is True
    assert summary.created_by == "ai:fake-model-1"
    assert summary.qa_count == 2
    assert summary.developer_count == 1
    assert summary.cited_segment_count == 3


def test_summarize_suite_counts_distinct_segments_not_citations() -> None:
    data = valid_suite_data()
    # Four citations across the suite, but only two distinct segments.
    data["qa"][0]["source_refs"] = [
        {"segment_id": "seg-002", "confidence": "explicit"},
        {"segment_id": "seg-009", "confidence": "explicit"},
    ]
    data["qa"][1]["source_refs"] = [{"segment_id": "seg-002", "confidence": "explicit"}]
    data["developer"][0]["source_refs"] = [{"segment_id": "seg-009", "confidence": "explicit"}]

    assert summarize_suite(TestSuite.model_validate(data)) == {
        "qa_count": 2,
        "developer_count": 1,
        "cited_segment_count": 2,
    }


def test_version_summary_survives_an_unreadable_artifact(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    """The one case that must not blow up: recording a rejection of a bad suite."""
    version = append(db_session, project_id, suite)
    summary = tv.version_summary(version, None)

    assert summary.qa_count == 0
    assert summary.developer_count == 0
    assert summary.cited_segment_count == 0
    assert summary.version_no == 1  # the row itself is still fully represented


def test_the_summary_shares_every_non_count_field_with_the_flow_summary() -> None:
    """`version_fields` supplies both, so the shared half must not drift."""
    from app.flow.schemas import FlowVersionSummary

    shared = {
        "id",
        "version_no",
        "parent_version_id",
        "origin",
        "is_current",
        "created_by",
        "created_at",
    }
    assert shared <= set(TestSuiteVersionSummary.model_fields)
    assert shared <= set(FlowVersionSummary.model_fields)
    assert set(TestSuiteVersionSummary.model_fields) - shared == {
        "qa_count",
        "developer_count",
        "cited_segment_count",
    }


# --- the two artifact lineages are independent ------------------------------------


def test_a_projects_first_suite_is_version_one_however_many_flows_exist(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    from app.flow import versioning as fv

    flow = Flow.model_validate(valid_flow_data())
    fv.append_version(
        db_session,
        project_id=project_id,
        flow=flow,
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:fake-model-1",
    )
    fv.append_version(
        db_session,
        project_id=project_id,
        flow=flow,
        origin=ArtifactOrigin.HUMAN_EDITED,
        created_by="human:reviewer",
    )

    assert append(db_session, project_id, suite).version_no == 1


def test_promoting_a_suite_does_not_demote_the_current_flow(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    from app.flow import versioning as fv

    flow_version = fv.append_version(
        db_session,
        project_id=project_id,
        flow=Flow.model_validate(valid_flow_data()),
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:fake-model-1",
    )
    append(db_session, project_id, suite)
    db_session.refresh(flow_version)

    assert flow_version.is_current is True
    assert fv.current_version(db_session, project_id) is flow_version


def test_a_suite_version_is_never_returned_by_the_flow_binding(
    db_session: Session, project_id: uuid.UUID, suite: TestSuite
) -> None:
    from app.flow import versioning as fv

    append(db_session, project_id, suite)
    assert fv.current_version(db_session, project_id) is None
    assert fv.get_version(db_session, project_id, 1) is None


# --- the append-only guarantee still holds for this table -------------------------


def test_the_stored_artifact_cannot_be_updated_in_place(
    db_session: Session,
    project_id: uuid.UUID,
    suite: TestSuite,
    smaller_suite: TestSuite,
) -> None:
    """The M1 trigger, reached through this binding's row.

    Inside a SAVEPOINT: the failed UPDATE poisons the transaction, and the
    session fixture rolls the outer one back afterwards, so the failure has to
    be contained to leave the fixture a live transaction to roll back.
    """
    version = append(db_session, project_id, suite)
    db_session.flush()

    savepoint = db_session.begin_nested()
    version.artifact = smaller_suite.model_dump(mode="json")
    with pytest.raises(sa.exc.DatabaseError):
        db_session.flush()
    savepoint.rollback()

    db_session.expire(version)
    assert TestSuite.model_validate(version.artifact) == suite
