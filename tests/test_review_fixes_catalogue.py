"""R-17: suite edits and approvals are held to the generation catalogue."""

from __future__ import annotations

from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.models.processing import ProcessingRun
from app.testgen.flow_pin import CATALOGUE_KEY
from tests.test_testgen_review import edit
from tests.testgen_fixtures import (
    Seeded,
    generate_suite,
    inferred,
    seed_approved,
    valid_suite_payload,
)


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


def _generation_run(db_session: Session, seeded: Seeded) -> ProcessingRun:
    return db_session.execute(
        sa.select(ProcessingRun)
        .where(
            ProcessingRun.project_id == seeded.project_id,
            ProcessingRun.input_summary[CATALOGUE_KEY].isnot(None),
        )
        .order_by(ProcessingRun.created_at.desc())
    ).scalar_one()


def test_a_generation_records_its_catalogue(db_session: Session, seeded: Seeded) -> None:
    generate_suite(db_session, seeded)
    recorded = _generation_run(db_session, seeded).input_summary[CATALOGUE_KEY]
    assert recorded and set(recorded) <= set(seeded.segment_ids)


def test_an_edit_may_not_cite_outside_the_catalogue(db_session: Session, seeded: Seeded) -> None:
    generate_suite(db_session, seeded)
    payload: dict[str, Any] = valid_suite_payload(seeded)
    cited = {
        ref["segment_id"] if isinstance(ref, dict) else ref
        for case in (*payload["qa"], *payload.get("developer", []))
        for ref in case.get("source_refs", [])
    }
    outside = [segment for segment in seeded.segment_ids if segment not in cited]
    if not outside:
        pytest.skip("every seeded segment is cited by the fixture suite")

    run = _generation_run(db_session, seeded)
    run.input_summary = {**run.input_summary, CATALOGUE_KEY: sorted(cited)}
    db_session.flush()

    payload["qa"][0]["source_refs"] = [
        *payload["qa"][0]["source_refs"],
        inferred(outside[0], "a segment the generator was never shown"),
    ]
    with pytest.raises(AppError) as exc:
        edit(db_session, seeded, payload)
    assert outside[0] in str(exc.value.to_dict())


def test_a_lineage_without_a_recorded_catalogue_keeps_the_project_rule(
    db_session: Session, seeded: Seeded
) -> None:
    generate_suite(db_session, seeded)
    run = _generation_run(db_session, seeded)
    run.input_summary = {k: v for k, v in run.input_summary.items() if k != CATALOGUE_KEY}
    db_session.flush()

    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [
        *payload["qa"][0]["source_refs"],
        inferred(seeded.seg(2), "allowed: any project segment, as before"),
    ]
    assert edit(db_session, seeded, payload).version_no == 2
