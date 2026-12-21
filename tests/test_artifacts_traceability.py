"""Generic traceability core tests (M5.1).

Pure: no database, no provider, no network.

**Deliberately no `Flow` anywhere in the first half.** The point of the
extraction is that `app.artifacts.traceability` judges claims it is handed
without knowing what produced them, so these tests hand it synthetic claims
carrying a claim taxonomy (`DemoKind`) the core has never heard of. If a rule
here needed a `Flow` to express, the extraction would not have been real.

The second half pins the compatibility promise instead: `app.flow.traceability`
must still produce byte-identical reports and errors through the core.
"""

import subprocess
import sys
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path

import pytest

from app.artifacts.traceability import (
    DEFAULT_VIOLATION_MESSAGE,
    Origin,
    ProblemKind,
    SourceRefProblem,
    TraceabilityReport,
    TracedClaim,
    check_claims,
    child_path,
    validate_claims,
)
from app.core.errors import TraceabilityError
from app.schemas.enums import SourceConfidence
from app.schemas.source import SourceRef

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOC = "7f3a91"
OTHER_DOC = "a2b8c4"


class DemoKind(StrEnum):
    """A claim taxonomy belonging to no real artifact.

    The core types `TracedClaim.kind` as the `StrEnum` base precisely so an
    artifact can bring its own set; using one that is not `ClaimKind` is what
    proves it.
    """

    ROOT = "root"
    ITEM = "item"
    CHILD = "child"


def sid(ordinal: int, doc_short_id: str = DOC) -> str:
    """A canonical segment ID, the way ingestion mints them."""
    return f"seg_{doc_short_id}_{ordinal:04d}"


#: The segments the fixture project owns. Anything else is unknown.
ALLOWED = frozenset(sid(i) for i in range(4))


def explicit(ordinal: int, doc_short_id: str = DOC) -> SourceRef:
    return SourceRef(segment_id=sid(ordinal, doc_short_id), confidence=SourceConfidence.EXPLICIT)


def inferred(ordinal: int, reason: str | None = "Derived from the policy") -> SourceRef:
    return SourceRef(
        segment_id=sid(ordinal),
        confidence=SourceConfidence.INFERRED,
        inference_reason=reason,
    )


def raw(segment_id: str) -> SourceRef:
    """An explicit ref citing whatever it is given, canonical or not."""
    return SourceRef(segment_id=segment_id, confidence=SourceConfidence.EXPLICIT)


def claim(
    path: str,
    *refs: SourceRef,
    kind: StrEnum = DemoKind.ITEM,
    requires_refs: bool = True,
) -> TracedClaim:
    return TracedClaim(path=path, kind=kind, source_refs=tuple(refs), requires_refs=requires_refs)


def root(*refs: SourceRef) -> TracedClaim:
    """An artifact root: its own refs are optional, like `Flow`'s."""
    return claim("", *refs, kind=DemoKind.ROOT, requires_refs=False)


def clean_claims() -> list[TracedClaim]:
    return [root(), claim("items[0]", explicit(0)), claim("items[1]", inferred(1))]


def kinds(report: TraceabilityReport) -> list[ProblemKind]:
    return [problem.kind for problem in report.problems]


# --- a clean pass ----------------------------------------------------------------


def test_clean_claims_report_ok() -> None:
    report = check_claims(clean_claims(), ALLOWED)
    assert report.ok is True
    assert report.problems == ()
    assert report.origin is Origin.AI_GENERATED


def test_confidence_counters_and_cited_ids() -> None:
    report = check_claims(clean_claims(), ALLOWED)
    assert (report.explicit_count, report.inferred_count) == (1, 1)
    assert report.cited_segment_ids == (sid(0), sid(1))


def test_the_core_accepts_a_claim_taxonomy_it_does_not_define() -> None:
    """`DemoKind` is not `app.flow.traceability.ClaimKind`, and nothing cares."""
    report = check_claims([claim("items[0]", kind=DemoKind.CHILD)], ALLOWED)
    assert report.problems[0].claim_kind is DemoKind.CHILD
    assert report.problems[0].to_dict()["claim_kind"] == "child"


def test_claims_may_be_a_generator() -> None:
    """The walkers return generators, so the core must consume one exactly once."""

    def walk() -> Iterator[TracedClaim]:
        yield from clean_claims()

    assert check_claims(walk(), ALLOWED) == check_claims(clean_claims(), ALLOWED)


# --- rule: every claim that requires refs must carry them --------------------------


def test_missing_refs_reported_for_ai_generated() -> None:
    report = check_claims([root(), claim("items[0]")], ALLOWED)
    assert kinds(report) == [ProblemKind.MISSING_REFS]
    problem = report.problems[0]
    assert problem.path == "items[0]"
    assert problem.segment_id is None
    assert problem.detail == "item carries no source_refs"


def test_missing_refs_exempt_for_human_edited() -> None:
    report = check_claims([root(), claim("items[0]")], ALLOWED, origin=Origin.HUMAN_EDITED)
    assert report.ok is True
    assert report.origin is Origin.HUMAN_EDITED


def test_a_root_claim_needs_no_refs_even_when_ai_generated() -> None:
    """`requires_refs=False` is how an artifact exempts its own root."""
    assert check_claims([root()], ALLOWED).ok is True


def test_an_unsourced_root_is_not_counted_as_a_claim() -> None:
    coverage = check_claims([root(), claim("items[0]", explicit(0))], ALLOWED).coverage
    assert (coverage.claim_count, coverage.claims_with_refs) == (1, 1)


# --- rule: malformed segment IDs ----------------------------------------------------


@pytest.mark.parametrize("bad", ["seg_bad", "seg_7f3a91_4", "login-screen", "SEG_7f3a91_0001"])
def test_malformed_segment_id_reported(bad: str) -> None:
    report = check_claims([root(), claim("items[0]", raw(bad))], ALLOWED)
    assert kinds(report) == [ProblemKind.MALFORMED_SEGMENT_ID]
    problem = report.problems[0]
    assert problem.path == "items[0].source_refs[0]"
    assert problem.detail == "segment_id is not a canonical seg_<doc>_<ordinal> identifier"


def test_a_malformed_id_is_reported_verbatim() -> None:
    """The report must be able to describe the very thing it exists to report."""
    report = check_claims([root(), claim("items[0]", raw("seg_bad"))], ALLOWED)
    assert report.problems[0].segment_id == "seg_bad"


def test_malformed_segment_id_applies_to_human_edits_too() -> None:
    """A citation that points nowhere is broken data whoever wrote it."""
    report = check_claims(
        [root(), claim("items[0]", raw("seg_bad"))], ALLOWED, origin=Origin.HUMAN_EDITED
    )
    assert kinds(report) == [ProblemKind.MALFORMED_SEGMENT_ID]


def test_a_malformed_id_is_never_also_reported_as_unknown() -> None:
    """One ref, one membership verdict: malformed short-circuits the lookup."""
    report = check_claims([root(), claim("items[0]", raw("seg_bad"))], ALLOWED)
    assert len(report.problems) == 1


def test_a_malformed_id_is_not_counted_as_cited() -> None:
    report = check_claims([root(), claim("items[0]", raw("seg_bad"))], ALLOWED)
    assert report.cited_segment_ids == ()
    assert report.coverage.cited_segment_count == 0


# --- rule: unknown segment IDs -----------------------------------------------------


def test_unknown_segment_reported() -> None:
    report = check_claims([root(), claim("items[0]", explicit(99))], ALLOWED)
    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]
    problem = report.problems[0]
    assert problem.segment_id == sid(99)
    assert problem.detail == "segment_id is not among the 4 segments available to this project"


def test_a_canonical_id_from_another_document_is_unknown() -> None:
    report = check_claims([root(), claim("items[0]", explicit(0, OTHER_DOC))], ALLOWED)
    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]
    assert report.problems[0].segment_id == sid(0, OTHER_DOC)


def test_unknown_segment_applies_to_human_edits_too() -> None:
    report = check_claims(
        [root(), claim("items[0]", explicit(99))], ALLOWED, origin=Origin.HUMAN_EDITED
    )
    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]


def test_an_unknown_segment_still_counts_toward_confidence() -> None:
    """The ref existed and was explicit; only its target was wrong."""
    report = check_claims([root(), claim("items[0]", explicit(99))], ALLOWED)
    assert (report.explicit_count, report.inferred_count) == (1, 0)


def test_no_allowed_segments_makes_every_citation_unknown() -> None:
    report = check_claims([root(), claim("items[0]", explicit(0))], frozenset())
    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]
    assert report.coverage.allowed_segment_count == 0
    assert report.coverage.segment_coverage == 0.0


# --- rule: inference reasons --------------------------------------------------------


def test_inferred_without_a_reason_reported_for_ai_generated() -> None:
    report = check_claims([root(), claim("items[0]", inferred(0, None))], ALLOWED)
    assert kinds(report) == [ProblemKind.MISSING_INFERENCE_REASON]
    problem = report.problems[0]
    assert problem.path == "items[0].source_refs[0]"
    assert problem.segment_id == sid(0)
    assert problem.detail == "inferred reference gives no inference_reason"


def test_inferred_without_a_reason_exempt_for_human_edited() -> None:
    report = check_claims(
        [root(), claim("items[0]", inferred(0, None))], ALLOWED, origin=Origin.HUMAN_EDITED
    )
    assert report.ok is True


def test_inferred_with_a_reason_is_clean() -> None:
    assert check_claims([root(), claim("items[0]", inferred(0))], ALLOWED).ok is True


def test_an_explicit_ref_never_needs_a_reason() -> None:
    assert check_claims([root(), claim("items[0]", explicit(0))], ALLOWED).ok is True


def test_a_missing_reason_is_reported_alongside_a_bad_target() -> None:
    """Two independent faults on one ref are two problems, not one."""
    ref = SourceRef(segment_id=sid(99), confidence=SourceConfidence.INFERRED, inference_reason=None)
    report = check_claims([root(), claim("items[0]", ref)], ALLOWED)
    assert kinds(report) == [
        ProblemKind.UNKNOWN_SEGMENT,
        ProblemKind.MISSING_INFERENCE_REASON,
    ]


# --- report and coverage ------------------------------------------------------------


def test_coverage_arithmetic() -> None:
    claims = [
        root(),
        claim("items[0]", explicit(0)),
        claim("items[1]", explicit(1)),
        claim("items[2]"),
    ]
    coverage = check_claims(claims, ALLOWED, origin=Origin.HUMAN_EDITED).coverage
    assert coverage.claim_count == 3
    assert coverage.claims_with_refs == 2
    assert coverage.claim_coverage == 0.6667
    assert coverage.allowed_segment_count == 4
    assert coverage.cited_segment_count == 2
    assert coverage.segment_coverage == 0.5


def test_coverage_of_no_claims_is_zero_not_an_error() -> None:
    coverage = check_claims([root()], ALLOWED).coverage
    assert (coverage.claim_count, coverage.claim_coverage) == (0, 0.0)


def test_a_segment_cited_twice_is_counted_once() -> None:
    claims = [root(), claim("items[0]", explicit(0)), claim("items[1]", explicit(0))]
    report = check_claims(claims, ALLOWED)
    assert report.cited_segment_ids == (sid(0),)
    assert report.coverage.cited_segment_count == 1
    # The references themselves are still both counted.
    assert report.explicit_count == 2


def test_cited_segment_ids_are_sorted() -> None:
    claims = [root(), claim("items[0]", explicit(2), explicit(0), explicit(1))]
    assert check_claims(claims, ALLOWED).cited_segment_ids == (sid(0), sid(1), sid(2))


def test_every_problem_is_collected_in_one_pass() -> None:
    claims = [
        root(),
        claim("items[0]"),
        claim("items[1]", raw("seg_bad")),
        claim("items[2]", explicit(99)),
        claim("items[3]", inferred(0, None)),
    ]
    report = check_claims(claims, ALLOWED)
    assert kinds(report) == [
        ProblemKind.MISSING_REFS,
        ProblemKind.MALFORMED_SEGMENT_ID,
        ProblemKind.UNKNOWN_SEGMENT,
        ProblemKind.MISSING_INFERENCE_REASON,
    ]


def test_problems_follow_the_order_the_claims_arrived_in() -> None:
    claims = [root(), claim("z"), claim("a")]
    assert [p.path for p in check_claims(claims, ALLOWED).problems] == ["z", "a"]


def test_problem_kinds_counts_are_key_sorted() -> None:
    claims = [root(), claim("items[0]"), claim("items[1]"), claim("items[2]", explicit(99))]
    report = check_claims(claims, ALLOWED)
    assert report.problem_kinds() == {"missing_refs": 2, "unknown_segment": 1}
    assert list(report.problem_kinds()) == sorted(report.problem_kinds())


def test_to_details_is_json_safe_and_carries_no_source_text() -> None:
    import json

    report = check_claims([root(), claim("items[0]", explicit(99))], ALLOWED)
    details = report.to_details()
    assert json.loads(json.dumps(details)) == details
    assert details["origin"] == "ai_generated"
    assert details["problem_count"] == 1
    assert details["problems_truncated"] is False
    assert details["coverage"]["allowed_segment_count"] == 4


def test_to_details_caps_the_problem_list() -> None:
    claims = [root(), *(claim(f"items[{i}]") for i in range(60))]
    report = check_claims(claims, ALLOWED)
    details = report.to_details()
    assert details["problem_count"] == 60
    assert len(details["problems"]) == 50
    assert details["problems_truncated"] is True
    # The report itself is never truncated — only its serialization.
    assert len(report.problems) == 60


def test_to_details_limit_is_adjustable() -> None:
    claims = [root(), *(claim(f"items[{i}]") for i in range(5))]
    details = check_claims(claims, ALLOWED).to_details(limit=2)
    assert len(details["problems"]) == 2
    assert details["problems_truncated"] is True


def test_ref_path_addresses_the_offending_reference() -> None:
    assert claim("items[0]", explicit(0)).ref_path(1) == "items[0].source_refs[1]"


def test_a_root_claims_refs_live_at_the_document_root() -> None:
    """An empty claim path must not produce a leading dot."""
    report = check_claims([root(raw("seg_bad"))], ALLOWED)
    assert report.problems[0].path == "source_refs[0]"


def test_child_path_handles_the_empty_root() -> None:
    assert child_path("", "screens[0]") == "screens[0]"
    assert child_path("screens[0]", "elements[1]") == "screens[0].elements[1]"


# --- validate_claims ---------------------------------------------------------------


def test_validate_returns_the_report_when_clean() -> None:
    report = validate_claims(clean_claims(), ALLOWED)
    assert report.ok is True


def test_validate_raises_with_the_reports_details() -> None:
    claims = [root(), claim("items[0]")]
    with pytest.raises(TraceabilityError) as exc:
        validate_claims(claims, ALLOWED)
    assert exc.value.details == check_claims([root(), claim("items[0]")], ALLOWED).to_details()
    assert exc.value.code == "traceability_error"


def test_validate_uses_the_callers_own_wording() -> None:
    with pytest.raises(TraceabilityError, match="test suite violates"):
        validate_claims(
            [root(), claim("items[0]")], ALLOWED, message="test suite violates the contract"
        )


def test_validate_falls_back_to_a_generic_message() -> None:
    with pytest.raises(TraceabilityError) as exc:
        validate_claims([root(), claim("items[0]")], ALLOWED)
    assert exc.value.message == DEFAULT_VIOLATION_MESSAGE


def test_validate_respects_the_origin_exemptions() -> None:
    """A human edit with an unsourced claim must not raise."""
    assert validate_claims([root(), claim("items[0]")], ALLOWED, origin=Origin.HUMAN_EDITED).ok


# --- enums and layering -------------------------------------------------------------


def test_origin_accepts_a_plain_string() -> None:
    assert check_claims([root()], ALLOWED, origin="human_edited").origin is Origin.HUMAN_EDITED


def test_an_unknown_origin_is_rejected() -> None:
    with pytest.raises(ValueError, match="imported"):
        check_claims([root()], ALLOWED, origin="imported")


def test_origin_mirrors_the_orm_enum() -> None:
    from app.models.enums import ArtifactOrigin

    assert [m.value for m in Origin] == [m.value for m in ArtifactOrigin]


def test_problem_kinds_are_the_one_closed_set() -> None:
    """Unchanged by the extraction — `app.flow.schemas` pins the same set."""
    assert {member.value for member in ProblemKind} == {
        "missing_refs",
        "unknown_segment",
        "malformed_segment_id",
        "missing_inference_reason",
        "dropped_refs",
    }


def test_dropped_refs_is_never_raised_by_the_core() -> None:
    """It is about a *change*, so only a review check can report it."""
    claims = [root(), claim("items[0]"), claim("items[1]", raw("seg_bad"))]
    assert ProblemKind.DROPPED_REFS not in kinds(check_claims(claims, ALLOWED))


def test_the_core_imports_no_database_or_vendor_sdk() -> None:
    """Checked in a clean interpreter: this session already imports SQLAlchemy.

    Both the module and the package are checked. The package must stay clean
    too, because importing `app.artifacts.traceability` runs
    `app/artifacts/__init__.py`, and that is what
    `app.flow.traceability`'s own purity guard now depends on.
    """
    code = (
        "import sys; import app.artifacts; import app.artifacts.traceability; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & "
        "{'sqlalchemy', 'anthropic', 'fastapi', 'psycopg', 'alembic', 'starlette'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_the_versioning_core_resolves_lazily_from_the_package() -> None:
    """`app.artifacts.append_version` works, but only pulls SQLAlchemy on access."""
    from app import artifacts
    from app.artifacts.versioning import append_version

    assert artifacts.append_version is append_version


def test_an_unknown_package_attribute_still_raises() -> None:
    from app import artifacts

    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        artifacts.nope  # noqa: B018


# --- the flow wrapper still behaves identically ------------------------------------


def test_flow_module_reexports_the_core_types_themselves() -> None:
    """Not copies: `app.flow.review` and `app.flow.schemas` import the problem
    model from `app.flow.traceability`, and it must be the same closed set."""
    from app.flow import traceability as flow_traceability

    assert flow_traceability.Origin is Origin
    assert flow_traceability.ProblemKind is ProblemKind
    assert flow_traceability.SourceRefProblem is SourceRefProblem
    assert flow_traceability.TracedClaim is TracedClaim
    assert flow_traceability.TraceabilityReport is TraceabilityReport


def test_flow_walker_helper_is_the_shared_one() -> None:
    from app.flow import traceability as flow_traceability

    assert flow_traceability._child is child_path


def test_check_traceability_is_the_core_over_the_flow_walker() -> None:
    from app.flow.traceability import check_traceability, walk_claims
    from tests.flow_fixtures import ALLOWED_SEGMENT_IDS, canonical_flow

    flow = canonical_flow()
    assert check_traceability(flow, ALLOWED_SEGMENT_IDS) == check_claims(
        walk_claims(flow), ALLOWED_SEGMENT_IDS
    )


@pytest.mark.parametrize("origin", [Origin.AI_GENERATED, Origin.HUMAN_EDITED])
def test_check_traceability_matches_the_core_for_a_broken_flow(origin: Origin) -> None:
    from app.flow.traceability import check_traceability, walk_claims
    from tests.flow_fixtures import ALLOWED_SEGMENT_IDS, flow_missing_refs

    flow = flow_missing_refs()
    assert check_traceability(flow, ALLOWED_SEGMENT_IDS, origin=origin) == check_claims(
        walk_claims(flow), ALLOWED_SEGMENT_IDS, origin=origin
    )


def test_validate_traceability_keeps_its_historical_message() -> None:
    """M3's wording, unchanged: it reaches `processing_runs.error_details`."""
    from app.flow.traceability import validate_traceability
    from tests.flow_fixtures import ALLOWED_SEGMENT_IDS, flow_missing_refs

    with pytest.raises(TraceabilityError) as exc:
        validate_traceability(flow_missing_refs(), ALLOWED_SEGMENT_IDS)
    assert exc.value.message == "flow violates the source traceability contract"


def test_flow_claim_kinds_are_unchanged() -> None:
    from app.flow.traceability import ClaimKind

    assert [m.value for m in ClaimKind] == [
        "flow",
        "screen",
        "element",
        "validation",
        "action",
        "rule",
        "navigation_edge",
    ]
