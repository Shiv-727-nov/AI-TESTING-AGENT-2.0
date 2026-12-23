"""Where a piece of executable detail came from, as a fact that travels with it.

**The third provenance axis, and the one that was missing.** Two already exist
and neither answers this question:

* `SourceRef.confidence` is *claim* provenance - does the segment state the
  claim, or was the claim derived from it. A fact about the evidence.
* `asserted_by` (`app.evidence.provenance`) is *stage* provenance - which
  pipeline stages produced or carried the reference.

Neither says what **kind** of evidence the segment is. A walkthrough segment
records what a browser actually rendered; a PDF segment records what someone
wrote about what the application should render. Those are different warrants for
the same sentence, and until now they were represented identically.

**What that cost.** `app.testgen.phase2.evidence._screen_controls` builds a
locator from a flow element's label and `ELEMENT_ROLES[element_type]` when no
recorded control matches its label. The `Locator` it produces is
indistinguishable from one read off a recorded DOM control - same `role`, same
`name`, same shape - so `role=list[name="Eligible services"]` reads as an
observed fact when it is a reading of a specification. A reviewer cannot tell
which they are looking at, and neither could the readiness assessment.

It cost something concrete. A quoted literal in an expected result was treated
as displayed text wherever it appeared: for a walkthrough that is sound,
because the capture recorded the page; for a specification it is not, because
the quote is a quote of the *document*. Five ParcelPilot cases reached
`text_contains "fresh quote and"` that way - a fragment of a specification
sentence asserted as though it were a label - and the only reason they were not
exported as execution-ready is that the attempt was withdrawn wholesale rather
than qualified. With this axis it can be qualified: see
`EvidenceIndex.displays_text`.

**One decision, in one place.** `modality_of` is the only function that decides
what kind a segment is, so reconstruction, test generation and conversion
cannot drift into three answers. It reads the metadata the ingestion adapters
write and nothing else - never the filename, never the project, never a
heuristic over the text.

Pure: no database, no provider, no network.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any

__all__ = [
    "OBSERVED_MODALITIES",
    "EvidenceModality",
    "modality_of",
    "segment_metadata",
    "weakest",
]


def segment_metadata(segment: Any) -> Mapping[str, Any]:
    """One segment's metadata, whichever shape the segment is.

    **The accessor that has to exist, because `.metadata` is a trap.** The ORM
    maps the column to `metadata_`: `metadata` is reserved on a declarative
    class, where it is SQLAlchemy's own `MetaData` object. So
    `SourceSegment.metadata` on a database row is not the column, is not a
    mapping, and is perfectly truthy.

    Every reader that reached for `.metadata` therefore saw nothing for a row
    loaded from the database while working correctly against the Pydantic
    schema a test passes it. That is not a hypothetical: the YouTube suite's
    108 walkthrough segments carry 1,346 recorded controls and 108 recorded
    URLs, and `EvidenceIndex.from_segments` indexed **none** of them - every
    locator unresolved, every case reported `missing_url`, and every
    walkthrough segment classified `DOCUMENT_SPECIFIED` because this module's
    own `modality_of` read the same attribute. The tests did not catch it
    because they build segments from the schema, which has a real `metadata`
    field.

    `metadata_` is preferred and `metadata` accepted, so a schema object, an
    ORM row and a plain test double all work - which is what the modules using
    this already claimed.
    """
    for attribute in ("metadata_", "metadata"):
        value = getattr(segment, attribute, None)
        if isinstance(value, Mapping):
            return value
    return {}


class EvidenceModality(StrEnum):
    """What kind of warrant a piece of executable detail rests on.

    Ordered weakest-last deliberately; `weakest` relies on it, because a step
    assembled from two sources is only as grounded as its weaker half.
    """

    #: A browser rendered it and the recorder wrote it down: an ARIA role, an
    #: accessible name, a URL, a page's text. The only modality that is
    #: evidence about the *application* rather than about a description of it.
    BROWSER_OBSERVED = "browser_observed"

    #: A document states it: a specification's field label, a stated selector,
    #: a quoted error message. Evidence about what the application is *meant*
    #: to do, which is a weaker warrant for a locator and no warrant at all
    #: that a particular string is rendered.
    DOCUMENT_SPECIFIED = "document_specified"

    #: An operator supplied it outside the source material - the base URL in
    #: Execution Setup, an environment label. Trustworthy about configuration
    #: and silent about the application's content.
    USER_SUPPLIED = "user_supplied"

    #: Derived rather than read: a role chosen from an element's declared
    #: *type*, a destination resolved from a screen name. Never a claim that
    #: anything was observed.
    INFERRED = "inferred"


#: The modalities that are evidence about the running application. A claim that
#: a particular string is displayed, or that a control answers to a particular
#: accessible name, needs one of these behind it.
OBSERVED_MODALITIES: frozenset[EvidenceModality] = frozenset({EvidenceModality.BROWSER_OBSERVED})

#: Metadata key the walkthrough adapter writes on every observation it records.
#: Its presence is what makes a segment a recording rather than a reading, and
#: it is the only signal used - a filename or a `source_type` of `html` can be
#: either.
_OBSERVATION_KIND = "observation_kind"

#: Keys only a recording carries. Any one of them is enough: an older capture
#: predating `observation_kind` still recorded roles and names.
_RECORDED_KEYS = ("controls", "target_role", "target_name", "screen_key")


def modality_of(segment: Any) -> EvidenceModality:
    """What kind of evidence one source segment is.

    **Read from the metadata the adapters write**, never from the filename, the
    project or the text. `app.ingestion.adapters.walkthrough` stamps every
    observation it records; a document adapter stamps none of it. So a segment
    carrying observation metadata is a recording and everything else is a
    reading - which is the honest default, because treating an unknown segment
    as observed is the one error that produces a false locator.

    Takes anything with metadata, so a `SourceSegment` schema, an ORM row and
    a test double all work without this module importing any of them — through
    `segment_metadata`, which is what makes that true of a database row rather
    than only of a schema object.
    """
    metadata = segment_metadata(segment)
    if not metadata:
        return EvidenceModality.DOCUMENT_SPECIFIED
    if metadata.get(_OBSERVATION_KIND):
        return EvidenceModality.BROWSER_OBSERVED
    if any(metadata.get(key) for key in _RECORDED_KEYS):
        return EvidenceModality.BROWSER_OBSERVED
    return EvidenceModality.DOCUMENT_SPECIFIED


#: How far from observed each modality is. A combined piece of detail takes the
#: largest, so "observed plus inferred" is inferred.
_RANK: dict[EvidenceModality, int] = {
    EvidenceModality.BROWSER_OBSERVED: 0,
    EvidenceModality.DOCUMENT_SPECIFIED: 1,
    EvidenceModality.USER_SUPPLIED: 2,
    EvidenceModality.INFERRED: 3,
}


def weakest(*modalities: EvidenceModality | None) -> EvidenceModality:
    """The weakest warrant among `modalities`, ignoring `None`.

    A step is only as grounded as its weakest part: a click whose selector was
    read off a recording but whose screen was resolved by name is not an
    observed fact. Defaults to `INFERRED` when nothing is known, because an
    absent warrant is not an observed one.
    """
    known = [modality for modality in modalities if modality is not None]
    if not known:
        return EvidenceModality.INFERRED
    return max(known, key=lambda modality: _RANK[modality])
