"""A 150-segment conversation must be batched, ordered, merged and paced.

The failure behind this file: the full 150-segment English transcript came back
from Vertex AI as 429 RESOURCE_EXHAUSTED on the *first* `flow_transcript_extract`
call, while the 27-segment transcript had just completed end to end.

The first request was not the problem, and these tests pin that down rather than
assume it. Measured against the real documents, the first extraction call of the
150-segment run is 16,983 prompt characters against 15,186 for the 27-segment run
that succeeded — 12% larger, both already bounded by `CHUNK_MAX_CHARS`. What
actually changes with transcript length is the *number* of calls: one, against
six, issued back to back. A per-minute quota answers a burst with 429, and
`app.llm.gemini` already classifies that status as "provider rate limit
exceeded" — a rate signal, not a size one.

So two things are proved here. That batching stays total and deterministic at 150
segments — every segment read exactly once, in order, with citations intact and a
merge that does not depend on how the work was split. And that the calls are
*paced*, so the same work no longer arrives as one burst.

Nothing here sleeps: pacing is driven through an injected clock.
"""

import uuid
from itertools import pairwise

import pytest

from app.config import Settings
from app.flow.service import (
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    TRANSCRIPT_NAVIGATION_PURPOSE,
    TRANSCRIPT_SECOND_LOOK_PURPOSE,
    FlowReconstructionService,
)
from app.flow.transcript import (
    CHUNK_MAX_CHARS,
    CHUNK_MAX_SEGMENTS,
    CHUNK_OVERLAP_SEGMENTS,
    EvidenceCategory,
    EvidenceStanding,
    TranscriptEvidence,
    TranscriptEvidenceBatch,
    chunk_segments,
    merge_evidence,
)
from app.schemas.enums import SourceConfidence, SourceType
from app.schemas.source import SourceRef, SourceSegment

DOCUMENT_ID = uuid.UUID("d4e5f6a7-b8c9-4d0e-1f2a-3b4c5d6e7f80")

#: The size of the conversation that failed. Nothing here is specific to it; the
#: same assertions hold for the other lengths in `test_any_length_is_total`.
FULL_RUN_SEGMENTS = 150


def segments(count: int, *, chars: int = 180) -> list[SourceSegment]:
    """`count` segments of a fixed size, in order, with real segment IDs."""
    return [
        SourceSegment(
            segment_id=f"seg_{DOCUMENT_ID.hex[:6]}_{ordinal:04d}",
            # Distinct text per segment, so a dropped or reordered segment
            # cannot hide behind an identical neighbour.
            text=f"turn {ordinal}: " + "x" * max(1, chars - len(f"turn {ordinal}: ")),
            source_type=SourceType.TRANSCRIPT,
            ordinal=ordinal,
        )
        for ordinal in range(count)
    ]


def finding(statement: str, segment_ids: list[str], *, standing: str = "confirmed"):
    """One extraction finding citing `segment_ids` explicitly."""
    return TranscriptEvidence(
        evidence_id="ev_0000",
        category=EvidenceCategory.VALIDATION,
        standing=EvidenceStanding(standing),
        normalized_statement=statement,
        source_refs=[
            SourceRef(segment_id=sid, confidence=SourceConfidence.EXPLICIT) for sid in segment_ids
        ],
    )


# --- 1 & 2: every segment is processed, and none is silently dropped -----------


def test_all_150_segments_reach_a_batch_exactly_once():
    """The headline claim: 150 segments in, 150 segments read, none twice."""
    source = segments(FULL_RUN_SEGMENTS)
    chunks = chunk_segments(source)

    owned = [sid for chunk in chunks for sid in chunk.own_segment_ids]

    assert len(owned) == FULL_RUN_SEGMENTS, "every segment is owned by some batch"
    assert len(set(owned)) == FULL_RUN_SEGMENTS, "and no segment is owned twice"
    assert set(owned) == {s.segment_id for s in source}, "the same segments, not others"


def test_no_segment_is_silently_dropped_by_the_segment_cap():
    """The new cap closes chunks earlier; it must not discard what it closes.

    The specific risk of adding a second bound: a boundary drawn on segment
    count rather than characters loses whatever was in flight. The totals above
    would catch it, so this asserts the text as well — a segment could in
    principle be present by ID and empty by content.
    """
    source = segments(FULL_RUN_SEGMENTS)
    chunks = chunk_segments(source)

    by_id = {s.segment_id: s for chunk in chunks for s in chunk.segments}
    assert len(by_id) == FULL_RUN_SEGMENTS
    for original in source:
        assert by_id[original.segment_id].text == original.text, "text travels verbatim"


@pytest.mark.parametrize("count", [1, 2, 27, 28, 54, 149, 150, 151, 400])
def test_any_length_is_total(count: int):
    """Totality is a property of the rule, not a fact about 150."""
    source = segments(count)
    owned = [sid for chunk in chunk_segments(source) for sid in chunk.own_segment_ids]
    assert owned == [s.segment_id for s in source]


def test_a_conversation_of_many_short_turns_is_still_bounded():
    """The case the character rule alone does not bound.

    150 segments of 20 characters is 3,000 characters — under `CHUNK_MAX_CHARS`,
    so the character rule would hand all 150 to one call and ask it for 150
    findings' worth of output. The segment cap is what bounds that, and this is
    the shape it exists for.
    """
    source = segments(FULL_RUN_SEGMENTS, chars=20)
    chunks = chunk_segments(source)

    assert len(chunks) > 1, "the character rule alone would not have split this"
    for chunk in chunks:
        assert len(chunk.own_segment_ids) <= CHUNK_MAX_SEGMENTS
    owned = [sid for chunk in chunks for sid in chunk.own_segment_ids]
    assert owned == [s.segment_id for s in source], "still total"


def test_an_oversized_segment_still_travels_whole():
    """A single segment larger than the whole budget is never split or dropped."""
    big = segments(1, chars=CHUNK_MAX_CHARS * 3)
    source = [*segments(2), *big]
    # Re-key the oversized one so IDs stay unique and ordered.
    source[2] = source[2].model_copy(update={"segment_id": "seg_d4e5f6_9999", "ordinal": 9})

    chunks = chunk_segments(source)
    owned = [sid for chunk in chunks for sid in chunk.own_segment_ids]

    assert owned == [s.segment_id for s in source]
    whole = [s for chunk in chunks for s in chunk.segments if s.segment_id == "seg_d4e5f6_9999"]
    assert whole and all(len(s.text) == CHUNK_MAX_CHARS * 3 for s in whole)


# --- 3: ordering ---------------------------------------------------------------


def test_batches_preserve_the_conversation_order():
    """Order is the whole basis of reading a conversation; it is not negotiable."""
    source = segments(FULL_RUN_SEGMENTS)
    chunks = chunk_segments(source)

    owned = [sid for chunk in chunks for sid in chunk.own_segment_ids]
    assert owned == [s.segment_id for s in source], "global order is the source order"

    assert [c.index for c in chunks] == list(range(len(chunks))), "indices ascend from 0"
    for chunk in chunks:
        ordinals = [s.ordinal for s in chunk.segments]
        assert ordinals == sorted(ordinals), "and order holds inside a batch too"


def test_the_overlap_is_the_previous_batchs_tail():
    """Overlap must be continuity, not an arbitrary repeat.

    A requirement established across a question and its answer is only visible
    if the repeated segments are exactly the ones that came immediately before.
    """
    chunks = chunk_segments(segments(FULL_RUN_SEGMENTS))
    assert len(chunks) > 1

    for previous, current in pairwise(chunks):
        assert current.overlap == CHUNK_OVERLAP_SEGMENTS
        repeated = current.segment_ids[: current.overlap]
        assert repeated == previous.segment_ids[-current.overlap :]


def test_the_first_batch_has_no_overlap_and_the_last_does_not_re_seed():
    chunks = chunk_segments(segments(FULL_RUN_SEGMENTS))
    assert chunks[0].overlap == 0
    assert chunks[0].own_segment_ids == chunks[0].segment_ids
    assert chunks[-1].own_segment_ids, "the final batch owns something"


# --- the batch size itself -----------------------------------------------------


def test_every_batch_is_bounded_in_both_dimensions():
    chunks = chunk_segments(segments(FULL_RUN_SEGMENTS))
    for chunk in chunks:
        assert len(chunk.own_segment_ids) <= CHUNK_MAX_SEGMENTS
        body = sum(len(s.text) for s in chunk.segments)
        # The bound is on what a chunk *owns*; carried overlap rides on top, and
        # a single oversized segment is allowed through whole by design.
        own_body = sum(len(s.text) for s in chunk.segments[chunk.overlap :])
        assert own_body <= CHUNK_MAX_CHARS or len(chunk.own_segment_ids) == 1
        assert body > 0


def test_the_bound_counts_what_the_provider_actually_receives():
    """The correction: `CHUNK_MAX_SEGMENTS` is a *total*, overlap included.

    It used to bound a chunk's own segments, with overlap riding on top, so a
    cap of 27 produced 30-segment provider calls — and the 27-segment run it was
    justified by had been 27 segments in total. The envelope was never the one
    that had been proven, and no test caught it because the assertion was
    written in the same wrong unit (`<= cap + overlap`).
    """
    chunks = chunk_segments(segments(FULL_RUN_SEGMENTS))

    for chunk in chunks:
        assert len(chunk.segments) <= CHUNK_MAX_SEGMENTS, (
            "the bound is on the whole batch, not on its own segments"
        )
    assert max(len(c.segments) for c in chunks) == CHUNK_MAX_SEGMENTS, (
        "and it is actually reached, so the bound is the one doing the work"
    )


def test_the_envelope_is_sized_from_the_worst_observed_output():
    """Sized against the truncating call, not the average.

    Across 21 real first-pass extraction calls output ran 57.7-143.2 tokens per
    segment. One then truncated at 9,982 of 10,000 on a 29-segment batch — a
    floor density of 344 tokens per segment, on the same chunk that had returned
    1,774, 2,153 and 1,848 on three earlier runs with identical input. Sizing
    for the mean would have kept the batch that could not finish.
    """
    ceiling = 10_000
    worst_completed = 143.2
    truncating_episode = 344.2

    batch = CHUNK_MAX_SEGMENTS
    assert batch * worst_completed < ceiling * 0.35, "ample room for the worst that finished"
    assert batch * truncating_episode < ceiling * 0.70, "and room for the one that did not"
    # The envelope that failed could not fit that episode at all.
    assert 30 * truncating_episode > ceiling, "which is why a 30-segment call truncated"


@pytest.mark.parametrize("bad", [0, -1])
def test_a_meaningless_cap_is_a_caller_bug(bad: int):
    with pytest.raises(ValueError, match="max_segments"):
        chunk_segments(segments(3), max_segments=bad)


def test_the_cap_is_a_parameter_so_the_rule_can_be_measured():
    """Not a hidden constant: a caller may bound a batch differently."""
    chunks = chunk_segments(segments(30), max_segments=5, overlap=0)
    assert [len(c.own_segment_ids) for c in chunks] == [5] * 6


# --- 4: evidence IDs and source_refs ------------------------------------------


def test_citations_still_name_the_original_segments_after_batching():
    """Batching must not put a chunk-local name anywhere near a citation."""
    source = segments(FULL_RUN_SEGMENTS)
    chunks = chunk_segments(source)
    ids = {s.segment_id for s in source}

    batches = [
        TranscriptEvidenceBatch(
            evidence=[finding(f"rule from batch {c.index}", [c.own_segment_ids[0]])]
        )
        for c in chunks
    ]
    merged = merge_evidence(batches)

    assert len(merged) == len(chunks)
    for item in merged:
        assert item.source_refs
        for ref in item.source_refs:
            assert ref.segment_id in ids, "an original seg_... ID, not a batch-local one"


def test_evidence_ids_are_reminted_in_order_across_batches():
    """IDs come from position in the merged set, so batching cannot collide them.

    Every batch names its first finding `ev_0000` — the extractor has no idea
    what the other calls returned. If those names survived the merge, a
    150-segment run would carry six items called `ev_0000` and coverage could not
    report on any of them.
    """
    batches = [
        TranscriptEvidenceBatch(evidence=[finding(f"rule {n}", [f"seg_d4e5f6_{n:04d}"])])
        for n in range(6)
    ]
    merged = merge_evidence(batches)

    assert [item.evidence_id for item in merged] == [f"ev_{n:04d}" for n in range(6)]
    assert len({item.evidence_id for item in merged}) == len(merged)


def test_a_requirement_restated_across_an_overlap_keeps_both_citations():
    """What overlap is for: the merge unions citations, it does not pick one."""
    same = "the coupon needs a minimum order"
    merged = merge_evidence(
        [
            TranscriptEvidenceBatch(evidence=[finding(same, ["seg_d4e5f6_0026"])]),
            TranscriptEvidenceBatch(evidence=[finding(same, ["seg_d4e5f6_0027"])]),
        ]
    )

    assert len(merged) == 1, "one requirement, not two"
    assert [ref.segment_id for ref in merged[0].source_refs] == [
        "seg_d4e5f6_0026",
        "seg_d4e5f6_0027",
    ]


def test_a_contradiction_across_batches_stays_a_contradiction():
    """Splitting the work must not manufacture agreement.

    The same wording confirmed by one call and left unresolved by another is two
    findings. Collapsing them would hand the flow a confident rule assembled out
    of disagreement — the thing the evidence model exists to prevent.
    """
    same = "guest checkout is allowed"
    merged = merge_evidence(
        [
            TranscriptEvidenceBatch(evidence=[finding(same, ["seg_d4e5f6_0010"])]),
            TranscriptEvidenceBatch(
                evidence=[finding(same, ["seg_d4e5f6_0040"], standing="unresolved")]
            ),
        ]
    )

    assert len(merged) == 2
    assert {item.standing for item in merged} == {
        EvidenceStanding.CONFIRMED,
        EvidenceStanding.UNRESOLVED,
    }


# --- 5: the merge is deterministic --------------------------------------------


def test_merging_the_same_batches_twice_gives_an_identical_result():
    batches = [
        TranscriptEvidenceBatch(
            evidence=[
                finding("a rule", ["seg_d4e5f6_0001"]),
                finding("another rule", ["seg_d4e5f6_0002"]),
            ]
        ),
        TranscriptEvidenceBatch(evidence=[finding("a rule", ["seg_d4e5f6_0003"])]),
    ]

    first = merge_evidence(batches)
    second = merge_evidence(batches)

    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]


def test_citations_are_ordered_within_a_finding_however_the_batches_arrived():
    """Six batches merging into one finding must not leave citation order to luck."""
    same = "pagination shows twenty products"
    out_of_order = ["seg_d4e5f6_0100", "seg_d4e5f6_0005", "seg_d4e5f6_0050"]
    merged = merge_evidence(
        [TranscriptEvidenceBatch(evidence=[finding(same, [sid])]) for sid in out_of_order]
    )

    assert len(merged) == 1
    assert [ref.segment_id for ref in merged[0].source_refs] == sorted(out_of_order)


def test_an_empty_batch_is_a_legitimate_answer():
    """A stretch of greetings establishes nothing, and six batches of six calls
    mean more chances for one to be legitimately empty."""
    merged = merge_evidence(
        [
            TranscriptEvidenceBatch(evidence=[]),
            TranscriptEvidenceBatch(evidence=[finding("a rule", ["seg_d4e5f6_0001"])]),
            TranscriptEvidenceBatch(evidence=[]),
        ]
    )
    assert [item.evidence_id for item in merged] == ["ev_0000"]


# --- pacing: the actual 429 countermeasure ------------------------------------


class FakeClock:
    """A monotonic clock and a sleep that records instead of waiting."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def paced(monkeypatch) -> tuple[FlowReconstructionService, FakeClock]:
    """A service with pacing on and a clock that never really sleeps."""
    clock = FakeClock()
    service = FlowReconstructionService(
        settings=Settings(_env_file=None, transcript_min_call_interval_seconds=6.0)
    )
    monkeypatch.setattr("app.flow.service.time", clock)
    return service, clock


def test_the_first_transcript_call_is_never_delayed(paced):
    """Pacing spreads a burst; it must not add latency to a run that has none."""
    service, clock = paced
    service._pace(TRANSCRIPT_EXTRACT_PURPOSE)
    assert clock.slept == []


def test_back_to_back_transcript_calls_are_spaced(paced):
    """The 150-segment shape: six extractions that would otherwise burst."""
    service, clock = paced

    for _ in range(6):
        service._pace(TRANSCRIPT_EXTRACT_PURPOSE)

    assert clock.slept == [6.0] * 5, "five gaps between six calls"


def test_a_call_that_took_longer_than_the_interval_waits_not_at_all(paced):
    """Why this is close to free: a thinking call is usually the slow part."""
    service, clock = paced
    service._pace(TRANSCRIPT_EXTRACT_PURPOSE)
    clock.advance(25.0)
    service._pace(TRANSCRIPT_EXTRACT_PURPOSE)
    assert clock.slept == []


def test_only_the_shortfall_is_waited(paced):
    service, clock = paced
    service._pace(TRANSCRIPT_EXTRACT_PURPOSE)
    clock.advance(4.0)
    service._pace(TRANSCRIPT_EXTRACT_PURPOSE)
    assert clock.slept == [2.0]


def test_every_transcript_purpose_is_paced(paced):
    """Second looks, synthesis and navigation count against the same quota."""
    service, clock = paced
    service._pace(TRANSCRIPT_EXTRACT_PURPOSE)
    for purpose in (
        TRANSCRIPT_SECOND_LOOK_PURPOSE,
        TRANSCRIPT_FLOW_PURPOSE,
        TRANSCRIPT_NAVIGATION_PURPOSE,
    ):
        service._pace(purpose)
    assert clock.slept == [6.0] * 3


def test_the_walkthrough_path_is_not_paced(paced):
    """One call per screen is the capture path's design, and it is untouched."""
    service, clock = paced
    service._pace("flow_reconstruction_stage1")
    service._pace("flow_reconstruction_stage1b")
    service._pace("flow_reconstruction_stage2")
    service._pace("flow_reconstruction")
    assert clock.slept == [], "no walkthrough call ever waits"


def test_a_zero_interval_disables_pacing(monkeypatch):
    """What the offline suite runs with, and an escape hatch for a dedicated quota."""
    clock = FakeClock()
    service = FlowReconstructionService(
        settings=Settings(_env_file=None, transcript_min_call_interval_seconds=0.0)
    )
    monkeypatch.setattr("app.flow.service.time", clock)

    for _ in range(6):
        service._pace(TRANSCRIPT_EXTRACT_PURPOSE)

    assert clock.slept == []


def test_pacing_is_not_a_retry():
    """The constraint under test: fewer provoked 429s, not quiet re-asking.

    Pacing changes *when* a call is made. It must not change how many are made,
    or a rate-limit fix would become a cost multiplier.
    """
    settings = Settings(_env_file=None, transcript_min_call_interval_seconds=6.0)
    assert settings.llm_max_retries == 0
    assert settings.flow_repair_attempts == 0


def test_the_worst_case_call_count_still_fits_the_run_budget():
    """The guard bounds the envelope from below, and must not be tripped by it.

    A smaller batch is safer per call and costs more calls, so the two pull
    against each other. This pins the arithmetic for the whole run: every
    extraction, every second look, synthesis, navigation and every
    representation batch, with repairs at 0.
    """
    settings = Settings(_env_file=None)
    chunks = chunk_segments(segments(FULL_RUN_SEGMENTS))

    extraction = len(chunks)
    worst_case = (
        extraction  # first pass
        + extraction  # at most one second look each
        + 1  # synthesis
        + 1  # navigation
        + settings.transcript_max_representation_batches
    )

    assert extraction == 10, "150 segments at an 18-segment batch"
    assert worst_case == 28
    assert worst_case <= settings.flow_max_provider_calls_per_run
    assert settings.flow_repair_attempts == 0, "no repair call is budgeted"
    assert settings.llm_max_retries == 0


def test_a_smaller_batch_costs_more_calls_and_now_fits_the_ceiling():
    """Why the envelope stops here, restated now that the ceiling has moved.

    This used to assert that the next step down *would not fit the run budget*,
    and that was true when the ceiling was 30: a smaller chunk size pushed the
    worst-case plan past it. The ceiling is now sized from the plan itself
    (2*chunks + 9, covering a 600-segment transcript), so that argument no
    longer holds — and saying it does would be stating a constraint the code no
    longer has.

    What is still true, and is what the chunk size actually rests on, is the
    recall argument in `app.flow.transcript`: the envelope was sized from
    observed output, and a smaller batch buys more calls for no measured gain.
    The cost side of the trade-off is pinned here so a future change to either
    number is a deliberate one.
    """
    settings = Settings(_env_file=None)
    default = chunk_segments(segments(FULL_RUN_SEGMENTS))
    smaller = chunk_segments(segments(FULL_RUN_SEGMENTS), max_segments=16)

    def worst_case(chunks: list) -> int:
        return 2 * len(chunks) + 2 + settings.transcript_max_representation_batches + 1

    assert len(smaller) > len(default), "a smaller bound means more units"
    assert worst_case(smaller) > worst_case(default), "and more calls"
    # Both fit now, which is the point of sizing the ceiling from the plan.
    assert worst_case(default) <= settings.flow_max_provider_calls_per_run
    assert worst_case(smaller) <= settings.flow_max_provider_calls_per_run
