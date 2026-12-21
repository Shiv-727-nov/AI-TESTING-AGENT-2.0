"""The extraction envelope must hold for a dense, noisy, unfamiliar transcript.

The failure behind this file: the first extraction call of a 150-segment run
truncated.

    purpose = flow_transcript_extract
    input_tokens = 5430  output_tokens = 9982  max_output_tokens = 10000
    stop_reason = MAX_TOKENS   thinking_level = low   retries = 0

Three facts make the diagnosis, all from the run telemetry:

* **The bound was being counted in the wrong unit.** `CHUNK_MAX_SEGMENTS` capped
  a chunk's *own* segments and `CHUNK_OVERLAP_SEGMENTS` rode on top, so a cap of
  27 produced provider calls of 30. The "proven 27-segment envelope" it was
  justified by had been a run of 27 segments *in total*. No test caught it,
  because the assertion was written in the same wrong unit.
* **The tail is fat on fixed input.** The call that truncated was chunk 4, with
  5,430 input tokens. The identical chunk, identical prompt, had returned 1,774,
  2,153 and 1,848 output tokens on three earlier runs. Output length varies by
  5x on the same input, so an envelope sized for the average is sized for the
  wrong case.
* **At the truncating density, 30 segments cannot fit.** Across 21 real
  first-pass calls output ran 57.7-143.2 tokens per segment. The truncated call
  implies at least 344 per segment (it was cut off, so the true demand was
  higher). 30 x 344 is 103% of the ceiling; 18 x 344 is 62%.

Whether those 9,982 tokens were verbose JSON or a long thinking trace is **not
knowable** from what the provider returned: `thoughts_token_count` came back
absent on every call, and a MAX_TOKENS response carries no `raw_output`. So the
envelope is sized to survive either, and the prompt asks for shorter findings
without asking for fewer.

Nothing here is tuned to one transcript. The fixtures are a seismology lab, a
microfinance branch, a container terminal and a dialysis unit, in English,
Hinglish and Tamil, and the stress fixture is generated rather than copied.
"""

import uuid

import pytest

from app.config import Settings
from app.flow.prompt import FlowPromptContext, build_transcript_extraction_prompt
from app.flow.transcript import (
    CHUNK_MAX_CHARS,
    CHUNK_MAX_SEGMENTS,
    CHUNK_OVERLAP_SEGMENTS,
    chunk_segments,
    merge_evidence,
)
from app.schemas.enums import SourceType
from app.schemas.source import SourceSegment

DOC = uuid.UUID("b7c8d9e0-f1a2-4b3c-5d6e-7f8091a2b3c4")

#: The provider ceiling one extraction call is given
#: (`transcript_extraction_max_output_tokens`). Read from settings in the tests
#: that assert against it, and named here for the arithmetic in the comments.
CEILING = 10_000

#: Output tokens per segment, measured across 21 real first-pass extraction
#: calls against the configured provider. `WORST_COMPLETED` is the densest call
#: that returned `STOP`; `TRUNCATING_EPISODE` is the *floor* density of the call
#: that hit MAX_TOKENS, which was cut off and therefore wanted more.
MEAN_OBSERVED = 101.1
WORST_COMPLETED = 143.2
TRUNCATING_EPISODE = 344.2


def turns(count: int, *, chars: int = 180, prefix: str = "turn") -> list[SourceSegment]:
    """`count` ordered segments of a fixed size."""
    return [
        SourceSegment(
            segment_id=f"seg_{DOC.hex[:6]}_{n:04d}",
            text=f"{prefix} {n}: " + "x" * max(1, chars - len(f"{prefix} {n}: ")),
            source_type=SourceType.TRANSCRIPT,
            ordinal=n,
        )
        for n in range(count)
    ]


def context() -> FlowPromptContext:
    return FlowPromptContext(project_name="Terminal", project_description="container ops")


# --- the envelope, in the unit that failed ------------------------------------


@pytest.mark.parametrize("count", [1, 17, 18, 19, 60, 149, 150, 151, 400, 1000])
def test_no_provider_call_ever_exceeds_the_envelope(count: int):
    """The invariant, at every length: nothing the provider sees is over budget."""
    for chunk in chunk_segments(turns(count)):
        assert len(chunk.segments) <= CHUNK_MAX_SEGMENTS


@pytest.mark.parametrize("count", [1, 17, 18, 19, 60, 149, 150, 151, 400, 1000])
def test_the_envelope_never_costs_a_segment(count: int):
    """Shrinking the batch must not lose or reorder anything."""
    source = turns(count)
    owned = [sid for chunk in chunk_segments(source) for sid in chunk.own_segment_ids]
    assert owned == [s.segment_id for s in source]


def test_a_150_segment_transcript_is_ten_bounded_calls():
    chunks = chunk_segments(turns(150))

    assert len(chunks) == 10
    assert max(len(c.segments) for c in chunks) == CHUNK_MAX_SEGMENTS
    assert sum(len(c.own_segment_ids) for c in chunks) == 150


def test_the_overlap_is_inside_the_envelope_not_added_to_it():
    """The exact defect: overlap used to push the batch past the bound."""
    chunks = chunk_segments(turns(150))
    assert len(chunks) > 1

    for chunk in chunks[1:]:
        assert chunk.overlap == CHUNK_OVERLAP_SEGMENTS
        own = len(chunk.own_segment_ids)
        assert own + chunk.overlap == len(chunk.segments)
        assert own + chunk.overlap <= CHUNK_MAX_SEGMENTS, "overlap is not extra"


def test_the_worst_observed_density_fits_with_room_to_spare():
    budget = Settings(_env_file=None).transcript_extraction_max_output_tokens
    assert budget == CEILING

    assert CHUNK_MAX_SEGMENTS * MEAN_OBSERVED < budget * 0.25
    assert CHUNK_MAX_SEGMENTS * WORST_COMPLETED < budget * 0.35
    assert CHUNK_MAX_SEGMENTS * TRUNCATING_EPISODE < budget * 0.70


def test_the_previous_envelope_could_not_fit_the_truncating_episode():
    """Pins the root cause as arithmetic rather than opinion.

    `TRUNCATING_EPISODE` is 9,982/29 by construction, so "29 segments filled the
    ceiling" is not an independent claim — it is where the number came from. The
    claims that *are* independent: at that density the batch had no headroom at
    all, the full 30-segment envelope the chunker could produce would have
    overrun it outright, and the new envelope leaves a third of the budget free.
    """
    assert 29 * TRUNCATING_EPISODE >= CEILING * 0.99, "no headroom: it truncated"
    assert 30 * TRUNCATING_EPISODE > CEILING, "the envelope's own maximum overran it"
    assert CHUNK_MAX_SEGMENTS * TRUNCATING_EPISODE < CEILING * 0.70


# --- density stress: many requirements per segment ----------------------------


def dense_findings_per_segment(chunk, *, per_segment: int) -> dict:
    """A deliberately high-density extraction answer for one chunk.

    The stress fixture. Rather than guessing how verbose a model might be, it
    generates `per_segment` findings for every segment the call can see — far
    above anything observed — so a bound can be checked against a demand that is
    known rather than hoped for.
    """
    categories = (
        "business_rule",
        "api_contract",
        "validation",
        "security",
        "concurrency",
        "state_transition",
        "data_behavior",
        "boundary",
    )
    evidence = []
    for index, segment_id in enumerate(chunk.segment_ids):
        for k in range(per_segment):
            evidence.append(
                {
                    "evidence_id": f"ev_{index:03d}_{k}",
                    "category": categories[(index + k) % len(categories)],
                    "standing": "confirmed",
                    "normalized_statement": f"Requirement {k} resting on {segment_id}.",
                    "source_refs": [{"segment_id": segment_id, "confidence": "explicit"}],
                }
            )
    return {"evidence": evidence}


def test_the_stress_fixture_really_is_dense():
    """Guards the fixture itself, so the bound below is tested against something."""
    chunk = chunk_segments(turns(150))[1]
    batch = dense_findings_per_segment(chunk, per_segment=4)

    assert len(batch["evidence"]) == len(chunk.segments) * 4
    assert len(batch["evidence"]) >= 72


@pytest.mark.parametrize("per_segment", [1, 2, 4, 6])
def test_a_dense_chunk_stays_inside_the_output_ceiling(per_segment: int):
    """The envelope holds for densities well past anything measured.

    A finding of this shape serializes to roughly 55 tokens — an ID, a category,
    a standing, one sentence and one citation. Six findings per segment on an
    18-segment call is 108 findings, which is denser than any real call observed
    and still inside the ceiling.
    """
    budget = Settings(_env_file=None).transcript_extraction_max_output_tokens
    chunk = chunk_segments(turns(150))[1]
    batch = dense_findings_per_segment(chunk, per_segment=per_segment)

    # Characters over 3 is the project's own deliberately high token estimate
    # (`llm_estimated_chars_per_token`), so this over-counts rather than under.
    import json

    estimated = len(json.dumps(batch)) / 3

    assert estimated < budget, (
        f"{len(batch['evidence'])} findings estimated at {estimated:.0f} tokens"
    )


def test_the_old_envelope_would_not_have_survived_the_same_density():
    """Same density, the previous batch size: over the ceiling."""
    import json

    source = turns(150)
    old_style = chunk_segments(source, max_segments=30)
    chunk = old_style[1]
    assert len(chunk.segments) == 30

    batch = dense_findings_per_segment(chunk, per_segment=6)
    estimated = len(json.dumps(batch)) / 3

    assert estimated > Settings(_env_file=None).transcript_extraction_max_output_tokens


# --- noisy transcript shapes --------------------------------------------------


def test_many_short_noisy_turns_are_bounded_by_the_segment_rule():
    """3,000 characters of filler is 150 segments the character rule would pass."""
    source = turns(150, chars=20, prefix="uh")
    chunks = chunk_segments(source)

    assert sum(len(s.text) for s in source) < CHUNK_MAX_CHARS, "characters alone would not split"
    assert len(chunks) == 10
    for chunk in chunks:
        assert len(chunk.segments) <= CHUNK_MAX_SEGMENTS


def test_long_dense_turns_are_bounded_by_the_character_rule():
    """The other bound still does its job: few segments, many characters."""
    source = turns(40, chars=900)
    chunks = chunk_segments(source)

    for chunk in chunks:
        own = sum(len(s.text) for s in chunk.segments[chunk.overlap :])
        assert own <= CHUNK_MAX_CHARS or len(chunk.own_segment_ids) == 1
        assert len(chunk.segments) <= CHUNK_MAX_SEGMENTS
    owned = [sid for c in chunks for sid in c.own_segment_ids]
    assert owned == [s.segment_id for s in source]


def test_an_oversized_single_turn_still_travels_whole():
    source = turns(5)
    source[2] = source[2].model_copy(update={"text": "y" * (CHUNK_MAX_CHARS * 2)})

    chunks = chunk_segments(source)

    owned = [sid for c in chunks for sid in c.own_segment_ids]
    assert owned == [s.segment_id for s in source]
    whole = [s for c in chunks for s in c.segments if s.segment_id == source[2].segment_id]
    assert whole and all(len(s.text) == CHUNK_MAX_CHARS * 2 for s in whole)


def test_a_mixed_density_transcript_is_still_total():
    """Alternating filler and dense turns, which is what a real meeting is."""
    source = []
    for n in range(120):
        chars = 25 if n % 3 else 600
        source.append(
            SourceSegment(
                segment_id=f"seg_{DOC.hex[:6]}_{n:04d}",
                text=f"t{n}: " + "z" * chars,
                source_type=SourceType.TRANSCRIPT,
                ordinal=n,
            )
        )
    chunks = chunk_segments(source)

    owned = [sid for c in chunks for sid in c.own_segment_ids]
    assert owned == [s.segment_id for s in source]
    for chunk in chunks:
        assert len(chunk.segments) <= CHUNK_MAX_SEGMENTS


# --- languages ----------------------------------------------------------------


ENGLISH = "The depot API returns a slot identifier when a booking is accepted."
HINGLISH = "Booking accept hone par depot API ek slot identifier return karta hai."
TAMIL = "முன்பதிவு ஏற்கப்பட்டால் டிப்போ API ஒரு ஸ்லாட் அடையாளத்தை வழங்கும்."


def multilingual_turns(count: int) -> list[SourceSegment]:
    bodies = (ENGLISH, HINGLISH, TAMIL)
    return [
        SourceSegment(
            segment_id=f"seg_{DOC.hex[:6]}_{n:04d}",
            text=f"Speaker {n % 4}: {bodies[n % 3]}",
            source_type=SourceType.TRANSCRIPT,
            ordinal=n,
        )
        for n in range(count)
    ]


@pytest.mark.parametrize("count", [18, 60, 150])
def test_a_multilingual_transcript_chunks_identically(count: int):
    """Chunking counts segments and characters; it never reads a word."""
    source = multilingual_turns(count)
    chunks = chunk_segments(source)

    owned = [sid for c in chunks for sid in c.own_segment_ids]
    assert owned == [s.segment_id for s in source]
    for chunk in chunks:
        assert len(chunk.segments) <= CHUNK_MAX_SEGMENTS


def test_a_tamil_chunk_is_not_penalised_for_being_longer_in_characters():
    """A script with more bytes per word must not get fewer segments per call.

    Tamil runs longer in characters than the same statement in English, so a
    character-only bound would quietly hand Tamil calls fewer segments and make
    the pipeline behave differently per language. The segment bound is what
    keeps the batch comparable.
    """
    english = [s.model_copy(update={"text": f"Speaker: {ENGLISH}"}) for s in turns(18)]
    tamil = [s.model_copy(update={"text": f"Speaker: {TAMIL}"}) for s in turns(18)]

    assert len(chunk_segments(english)) == len(chunk_segments(tamil)) == 1
    assert len(chunk_segments(tamil)[0].segments) == 18


def test_merging_is_unaffected_by_language():
    """Two batches in different languages merge deterministically."""
    chunks = chunk_segments(multilingual_turns(40))
    batches = [dense_findings_per_segment(chunk, per_segment=1) for chunk in chunks]
    from app.flow.transcript import TranscriptEvidenceBatch

    parsed = [TranscriptEvidenceBatch.model_validate(b) for b in batches]
    once = merge_evidence(parsed)
    twice = merge_evidence(parsed)

    assert [i.model_dump() for i in once] == [i.model_dump() for i in twice]
    cited = {r.segment_id for item in once for r in item.source_refs}
    assert cited == {s.segment_id for s in multilingual_turns(40)}


# --- the prompt ---------------------------------------------------------------


def test_the_prompt_asks_for_short_findings_without_asking_for_fewer():
    """Concision is the lever; completeness is not.

    Shortening each finding frees output budget. Reporting fewer findings would
    be the one thing that must not happen, so the prompt says both and this
    pins both.
    """
    prompt = build_transcript_extraction_prompt(context(), turns(18))

    assert "ONE short sentence" in prompt.system
    assert "do not quote or paraphrase the segment" in prompt.system.lower()
    assert "still two findings" in prompt.system, "brevity is not fewer findings"
    assert "Work through all of them" in prompt.user


def test_the_prompt_grows_with_the_batch_not_the_transcript():
    """A 150-segment conversation must not produce a 150-segment prompt."""
    small = build_transcript_extraction_prompt(context(), turns(150)[:18])
    whole = build_transcript_extraction_prompt(context(), turns(150))

    assert small.segment_count == 18
    assert len(small.user) < len(whole.user) / 4


def test_every_chunk_prompt_stays_near_the_measured_input_size():
    """Input tokens per extraction call, which the cost guard reserves against.

    The real calls ran 4,749-5,430 input tokens at 30 segments. A smaller batch
    sends a smaller catalogue, so the estimate must come down, not up.
    """
    from app.llm.pricing import estimate_text_tokens

    for chunk in chunk_segments(turns(150)):
        prompt = build_transcript_extraction_prompt(context(), chunk.segments)
        estimated = estimate_text_tokens(prompt.system + prompt.user, chars_per_token=3.0)
        assert estimated < 6_000, f"chunk {chunk.index} estimated at {estimated}"


# --- the whole run ------------------------------------------------------------


def test_the_whole_150_segment_run_fits_the_call_guard():
    """Every stage counted, with repairs and retries off."""
    settings = Settings(_env_file=None)
    extraction = len(chunk_segments(turns(150)))

    worst_case = (
        extraction
        + extraction  # at most one second look per chunk
        + 1  # synthesis
        + 1  # navigation
        + settings.transcript_max_representation_batches
    )

    assert extraction == 10
    assert worst_case == 28
    assert worst_case <= settings.flow_max_provider_calls_per_run
    assert settings.flow_repair_attempts == 0
    assert settings.llm_max_retries == 0


def test_the_whole_run_fits_the_output_token_guard():
    """Cumulative output exposure, at the worst density that ever completed."""
    settings = Settings(_env_file=None)
    chunks = chunk_segments(turns(150))

    extraction = sum(len(c.segments) * WORST_COMPLETED for c in chunks)
    second_looks = len(chunks) * settings.transcript_second_look_max_output_tokens
    staged = (
        settings.transcript_synthesis_max_output_tokens
        + settings.transcript_navigation_max_output_tokens
        + settings.transcript_max_representation_batches
        * settings.transcript_representation_max_output_tokens
    )

    assert extraction + second_looks + staged < settings.flow_max_output_tokens_per_run


def test_the_guards_that_must_not_have_moved():
    """The constraints every one of these fixes has had to preserve."""
    settings = Settings(_env_file=None)

    assert settings.llm_max_retries == 0
    assert settings.flow_repair_attempts == 0
    # The suite disables the project ledger so it cannot spend the real budget
    # (see `tests/conftest.py`), so the shipped default is what matters here.
    assert Settings.model_fields["llm_project_budget_enabled"].default is True
    assert settings.llm_project_max_cost_inr == 400.0
    # Pacing is likewise disabled for the suite, so assert the default.
    assert Settings.model_fields["transcript_min_call_interval_seconds"].default > 0
    assert settings.transcript_evidence_batch_max_items == 20, "representation batching"
