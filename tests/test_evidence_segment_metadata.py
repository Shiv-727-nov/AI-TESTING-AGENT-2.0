"""Segment metadata is read from a database row, not only from a schema object.

**The defect this file exists for, and why the suite did not catch it.** The
ORM maps `source_segments.metadata` to the attribute `metadata_`, because
`metadata` is reserved on a SQLAlchemy declarative class — there it is the
`MetaData` object describing the schema. So `SourceSegment.metadata` on a row
loaded from the database is not the column, is not a mapping, and is perfectly
truthy.

Every reader of a segment's metadata reached for `.metadata`. Against the
Pydantic `SourceSegment` schema, which has a real `metadata` field, that works
— and every existing test builds the schema. Against a database row it silently
returned nothing, and *that* is the shape every production caller passes:
`convert_suite` is handed ORM rows by the review endpoint, the readiness
endpoint and the execution service alike.

What it cost, measured on the stored YouTube suite (81 cases, sourced from a
108-segment walkthrough capture carrying 1,346 recorded controls and 108
recorded URLs):

* `EvidenceIndex` indexed **0** controls and **0** URLs;
* every case was reported `missing_url` unless the project's own URL stood in;
* no step resolved a locator from the recording, so the symbolic targets the
  generator wrote (`shorts_nav`, `search-input`, `guide`) had nothing to
  resolve *against*;
* `modality_of` classified every walkthrough segment `document_specified`,
  because it read the same attribute — collapsing the observed/inferred
  distinction the rest of the pipeline is built on.

Fixing it moved that suite from 11 execution-ready cases to 55.

So these tests use **ORM rows**, deliberately, and assert the thing the
docstrings already claimed: a schema object, an ORM row and a plain double all
read alike. Offline: the rows are constructed, never persisted.
"""

from __future__ import annotations

import uuid
from typing import Any, ClassVar

import pytest

from app.evidence.modality import EvidenceModality, modality_of, segment_metadata
from app.models import SourceSegment as SourceSegmentRow
from app.schemas.enums import SourceType
from app.schemas.source import SourceSegment as SourceSegmentSchema
from app.testgen.phase2.evidence import EvidenceIndex

#: One screen observation, as `app.ingestion.adapters.walkthrough` writes it.
WALKTHROUGH_METADATA: dict[str, Any] = {
    "input_format": "walkthrough",
    "capture_version": 1,
    "observation_index": 0,
    "observation_kind": "screen",
    "screen_key": "home",
    "url": "https://app.example.test/",
    "control_count": 2,
    "controls": [
        {"role": "button", "name": "Sign in"},
        {"role": "textbox", "name": "Email"},
    ],
}

TEXT = 'Screen "Home" at /. Fields: Email (text). Buttons: Sign in.'


def orm_row() -> SourceSegmentRow:
    """A segment exactly as the database hands one back. Never persisted."""
    return SourceSegmentRow(
        id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        segment_id="seg_abc123_0000",
        text=TEXT,
        source_type=SourceType.HTML,
        ordinal=0,
        metadata_=dict(WALKTHROUGH_METADATA),
    )


def schema_row() -> SourceSegmentSchema:
    return SourceSegmentSchema(
        segment_id="seg_abc123_0000",
        text=TEXT,
        source_type=SourceType.HTML,
        ordinal=0,
        metadata=dict(WALKTHROUGH_METADATA),
    )


class _Double:
    """A plain object with a `metadata` dict, as a test double supplies."""

    segment_id = "seg_abc123_0000"
    text = TEXT
    metadata: ClassVar[dict[str, Any]] = dict(WALKTHROUGH_METADATA)


# --- the accessor ------------------------------------------------------------------


def test_an_orm_rows_metadata_attribute_is_not_the_column() -> None:
    """The trap itself, pinned so nobody reintroduces the direct read.

    If this ever fails because `.metadata` *is* the column, the accessor can be
    simplified — but until then it is the reason it exists.
    """
    row = orm_row()
    assert not isinstance(row.metadata, dict)
    assert isinstance(row.metadata_, dict)


@pytest.mark.parametrize(
    "segment",
    [
        pytest.param(orm_row(), id="orm"),
        pytest.param(schema_row(), id="schema"),
        pytest.param(_Double(), id="double"),
    ],
)
def test_metadata_reads_the_same_from_every_segment_shape(segment: Any) -> None:
    read = segment_metadata(segment)
    assert read["screen_key"] == "home"
    assert read["url"] == "https://app.example.test/"
    assert len(read["controls"]) == 2


def test_a_segment_without_metadata_reads_as_empty_rather_than_raising() -> None:
    class Bare:
        segment_id = "seg_abc123_0001"

    assert segment_metadata(Bare()) == {}


# --- what the bug actually broke ------------------------------------------------------


@pytest.mark.parametrize(
    "segment",
    [pytest.param(orm_row(), id="orm"), pytest.param(schema_row(), id="schema")],
)
def test_a_walkthrough_row_is_classified_as_browser_observed(segment: Any) -> None:
    """The observed/inferred distinction has to survive a round trip through the DB.

    Classifying a recording as `document_specified` does not merely mislabel
    it: `EvidenceIndex.displays_text` then refuses to ground any claim on it,
    so the capture stops being usable as evidence at all.
    """
    assert modality_of(segment) is EvidenceModality.BROWSER_OBSERVED


@pytest.mark.parametrize(
    "segment",
    [pytest.param(orm_row(), id="orm"), pytest.param(schema_row(), id="schema")],
)
def test_recorded_controls_and_urls_are_indexed_from_either_shape(segment: Any) -> None:
    """The index is what every locator resolves against. Empty, nothing resolves."""
    index = EvidenceIndex.from_segments([segment])

    assert index.screen_urls == {"home": ("https://app.example.test/", ("seg_abc123_0000",))}
    assert sorted(index.controls) == ["email", "sign in"]
    assert index.controls["sign in"].role == "button"
    assert index.controls["sign in"].name == "Sign in"
    # Read off a recording, so a claim about the application may rest on it.
    assert index.controls["sign in"].observed


def test_an_orm_row_and_a_schema_object_produce_identical_indexes() -> None:
    """The property the modules' docstrings already promised."""
    from_orm = EvidenceIndex.from_segments([orm_row()])
    from_schema = EvidenceIndex.from_segments([schema_row()])

    assert from_orm.screen_urls == from_schema.screen_urls
    assert sorted(from_orm.controls) == sorted(from_schema.controls)
    for key, locator in from_orm.controls.items():
        twin = from_schema.controls[key]
        assert (locator.role, locator.name, locator.modality) == (
            twin.role,
            twin.name,
            twin.modality,
        )
