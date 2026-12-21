"""Flow prompt tests (M3, step 2).

Pure tests: no database, no provider, no network. They pin the rendering
format, the deterministic ordering, the traceability rules the prompt must
state, and the hard segment budget.
"""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from app.core.errors import AppError
from app.flow.prompt import (
    DEFAULT_MAX_SEGMENTS,
    LANGUAGE_RULES,
    PROMPT_VERSION,
    STAGE1_PROMPT_VERSION,
    STAGE1_SYSTEM_PROMPT,
    STAGE1B_PROMPT_VERSION,
    STAGE2_PROMPT_VERSION,
    STAGE2_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TRACEABILITY_RULES,
    FlowPromptContext,
    build_flow_prompt,
    build_stage1_prompt,
    build_stage1_repair_prompt,
    order_segments,
    render_segment,
    render_segments,
)
from app.schemas.source import SourceSegment

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOC_A = "7f3a91"
DOC_B = "a2b8c4"

CONTEXT = FlowPromptContext(
    project_name="Authentication Screens",
    project_description="Login and registration flows",
    website_name="Demo E-Commerce Application",
    website_base_url="https://demo-shop.example.com",
)


def sid(doc_short_id: str, ordinal: int) -> str:
    """A canonical segment ID, the way ingestion mints them."""
    return f"seg_{doc_short_id}_{ordinal:04d}"


def segment(
    segment_id: str,
    text: str = "The user enters an email address on the login screen.",
    *,
    source_type: str = "text",
    ordinal: int = 0,
    page: int | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> SourceSegment:
    return SourceSegment.model_validate(
        {
            "segment_id": segment_id,
            "text": text,
            "source_type": source_type,
            "ordinal": ordinal,
            "page": page,
            "start_time": start_time,
            "end_time": end_time,
            "metadata": metadata or {},
        }
    )


def catalogue(count: int, *, doc_short_id: str = DOC_A) -> list[SourceSegment]:
    return [
        segment(sid(doc_short_id, i), f"Sentence number {i} about the login screen.", ordinal=i)
        for i in range(count)
    ]


# --- segment rendering --------------------------------------------------------


def test_rendering_includes_the_segment_id() -> None:
    rendered = render_segment(segment(sid(DOC_A, 4)))
    assert rendered.startswith(f"[{sid(DOC_A, 4)}] ")


def test_rendering_includes_source_type_and_ordinal() -> None:
    rendered = render_segment(segment(sid(DOC_A, 7), source_type="markdown", ordinal=7))
    assert "(markdown, ordinal 7)" in rendered


def test_page_is_rendered_when_present() -> None:
    rendered = render_segment(segment(sid(DOC_B, 3), source_type="pdf", ordinal=3, page=4))
    assert "(pdf, ordinal 3, page 4)" in rendered


def test_page_is_absent_when_the_segment_has_none() -> None:
    assert "page" not in render_segment(segment(sid(DOC_A, 0)))


def test_timestamp_range_is_rendered_when_present() -> None:
    rendered = render_segment(
        segment(
            sid(DOC_B, 7),
            source_type="transcript",
            ordinal=7,
            start_time=5.0,
            end_time=3725.0,
        )
    )
    assert "00:00:05-01:02:05" in rendered


def test_start_timestamp_alone_is_rendered() -> None:
    rendered = render_segment(
        segment(sid(DOC_B, 1), source_type="transcript", ordinal=1, start_time=75.5)
    )
    assert "00:01:15" in rendered and "-" not in rendered.split(")")[0]


def test_speaker_is_rendered_when_present() -> None:
    rendered = render_segment(
        segment(
            sid(DOC_B, 2),
            source_type="transcript",
            ordinal=2,
            start_time=20.0,
            metadata={"speaker": "Bob"},
        )
    )
    assert "speaker Bob" in rendered


@pytest.mark.parametrize("speaker", ["", "   ", None, 42])
def test_unusable_speaker_is_not_rendered(speaker: object) -> None:
    rendered = render_segment(segment(sid(DOC_A, 0), metadata={"speaker": speaker}))
    assert "speaker" not in rendered


def test_source_text_is_reproduced_verbatim() -> None:
    text = "  The user's e-mail — and password — are required.  "
    rendered = render_segment(segment(sid(DOC_A, 0), text))
    assert rendered.endswith(text), "source text must not be stripped or rewritten"


def test_multiline_text_is_reproduced_verbatim() -> None:
    text = "def validate_email(value):\n    return '@' in value"
    assert text in render_segment(segment(sid(DOC_A, 0), text))


def test_catalogue_entries_are_separated_by_a_blank_line() -> None:
    rendered = render_segments(
        [
            segment(sid(DOC_A, 0), "def login():\n    return True"),
            segment(sid(DOC_A, 1), "The dashboard is displayed.", ordinal=1),
        ]
    )
    assert f"\n\n[{sid(DOC_A, 1)}]" in rendered


# --- deterministic ordering ---------------------------------------------------


def test_ordering_groups_by_document_then_ordinal() -> None:
    segments = [
        segment(sid(DOC_B, 1), ordinal=1),
        segment(sid(DOC_A, 1), ordinal=1),
        segment(sid(DOC_B, 0), ordinal=0),
        segment(sid(DOC_A, 0), ordinal=0),
    ]
    assert [s.segment_id for s in order_segments(segments)] == [
        sid(DOC_A, 0),
        sid(DOC_A, 1),
        sid(DOC_B, 0),
        sid(DOC_B, 1),
    ]


def test_ordering_is_independent_of_input_order() -> None:
    segments = catalogue(6)
    forwards = order_segments(segments)
    backwards = order_segments(list(reversed(segments)))
    assert [s.segment_id for s in forwards] == [s.segment_id for s in backwards]


def test_non_canonical_ids_still_order_deterministically() -> None:
    segments = [segment("seg-b", ordinal=1), segment("seg-a", ordinal=0)]
    assert [s.segment_id for s in order_segments(segments)] == ["seg-a", "seg-b"]


def test_the_whole_prompt_is_deterministic() -> None:
    segments = catalogue(5)
    first = build_flow_prompt(CONTEXT, segments)
    second = build_flow_prompt(CONTEXT, list(reversed(segments)))
    assert first == second


# --- the system prompt --------------------------------------------------------


@pytest.mark.parametrize(
    "phrase",
    [
        "copied verbatim",  # cite only supplied IDs
        "not in the catalogue",
        "`source_refs`",  # every meaningful claim needs refs
        "will be rejected",
        'confidence "explicit"',
        'confidence "inferred"',
        "`inference_reason`",
        "Do not invent screens",
        "SAME screen",  # action.element_id
        "`from_screen_id` and `to_screen_id`",
    ],
)
def test_system_prompt_states_the_traceability_rules(phrase: str) -> None:
    assert phrase in SYSTEM_PROMPT


@pytest.mark.parametrize(
    "produced", ["screens", "elements", "actions", "business rules", "navigation edges"]
)
def test_system_prompt_names_what_to_reconstruct(produced: str) -> None:
    assert produced in SYSTEM_PROMPT


def test_prompt_uses_the_fixed_system_constant() -> None:
    assert build_flow_prompt(CONTEXT, catalogue(2)).system is SYSTEM_PROMPT


def test_prompt_is_versioned() -> None:
    assert build_flow_prompt(CONTEXT, catalogue(2)).prompt_version == PROMPT_VERSION
    assert isinstance(PROMPT_VERSION, int)


# --- construction order (rules 10-14) -----------------------------------------
#
# Added after Gemini 3 Flash repeatedly produced navigation edges whose
# `action_id` named an action it never declared — and, given only "that
# reference dangles", repaired it by dropping the reference rather than by
# declaring the action. These pin the instructions that address both halves.


@pytest.mark.parametrize(
    "phrase",
    [
        "CONSTRUCTION ORDER",
        "one stage at a time",  # 10. screens -> elements -> actions -> ids -> edges
        "and only then the navigation edges",
        "not only in the navigation edge it causes",  # 11. declare the action
        "may name an `action_id` only if you have already",  # 12. no dangling ref
        "leave `action_id` null",
        "omit the edge",  # 13. drop the edge, never invent a reference
        "Before returning, check every navigation edge once more",  # 14. final pass
    ],
)
def test_system_prompt_states_the_construction_order(phrase: str) -> None:
    assert phrase in SYSTEM_PROMPT


def test_construction_order_rules_are_numbered_after_the_structural_rules() -> None:
    """The prompt numbers ascending across every section; 10-14 continue it."""
    for number in range(10, 15):
        assert f"\n{number}. " in SYSTEM_PROMPT

    assert SYSTEM_PROMPT.index("\n10. ") > SYSTEM_PROMPT.index("\n9. ")
    assert SYSTEM_PROMPT.index("CONSTRUCTION ORDER") > SYSTEM_PROMPT.index("STRUCTURAL RULES")


def test_construction_order_comes_before_the_closing_style_note() -> None:
    """A final-check instruction is the last thing read before generating."""
    assert SYSTEM_PROMPT.index("\n14. ") < SYSTEM_PROMPT.index("Write descriptions in")


def test_declaring_actions_does_not_relax_traceability() -> None:
    """Rule 11 asks for more actions, so it must restate what each one still owes."""
    rule = SYSTEM_PROMPT.split("\n11. ")[1].split("\n12. ")[0]
    assert "does not relax rules 2 and 5" in rule
    assert "`source_refs`" in rule
    assert "a movement the source never describes is still not an action" in rule


def test_the_traceability_rules_are_unchanged_by_the_new_section() -> None:
    """Rules 1-9 are version 1 verbatim; only text after rule 9 was added."""
    head = SYSTEM_PROMPT.split("CONSTRUCTION ORDER")[0]
    assert head.rstrip().endswith("when the source makes that clear.")
    for number in range(10, 15):
        assert f"\n{number}. " not in head


# --- the user prompt ----------------------------------------------------------


def test_user_prompt_carries_the_application_context() -> None:
    user = build_flow_prompt(CONTEXT, catalogue(2)).user
    assert "Demo E-Commerce Application" in user
    assert "https://demo-shop.example.com" in user
    assert "Authentication Screens" in user
    assert "Login and registration flows" in user


def test_context_without_a_website_still_builds() -> None:
    user = build_flow_prompt(
        FlowPromptContext(project_name="Checkout and Payment"), catalogue(2)
    ).user
    assert "Checkout and Payment" in user
    assert "Application:" not in user


def test_every_segment_appears_in_the_user_prompt() -> None:
    segments = catalogue(12)
    prompt = build_flow_prompt(CONTEXT, segments)
    for source in segments:
        assert f"[{source.segment_id}]" in prompt.user
        assert source.text in prompt.user


def test_segment_ids_are_recorded_in_rendered_order() -> None:
    prompt = build_flow_prompt(CONTEXT, list(reversed(catalogue(4))))
    assert prompt.segment_ids == tuple(sid(DOC_A, i) for i in range(4))
    assert prompt.segment_count == 4


def test_user_prompt_reports_the_segment_count() -> None:
    assert "SOURCE SEGMENTS (3)" in build_flow_prompt(CONTEXT, catalogue(3)).user


# --- the segment budget -------------------------------------------------------


def test_budget_succeeds_exactly_at_the_limit() -> None:
    prompt = build_flow_prompt(CONTEXT, catalogue(5), max_segments=5)
    assert prompt.segment_count == 5


def test_budget_exceeded_raises_an_application_error() -> None:
    with pytest.raises(AppError) as exc:
        build_flow_prompt(CONTEXT, catalogue(6), max_segments=5)

    assert "too many source segments" in exc.value.message
    assert exc.value.details["segment_count"] == 6
    assert exc.value.details["max_segments"] == 5


def test_budget_failure_does_not_truncate() -> None:
    """The cap must fail loudly rather than silently dropping evidence."""
    with pytest.raises(AppError):
        build_flow_prompt(CONTEXT, catalogue(DEFAULT_MAX_SEGMENTS + 1))


def test_empty_catalogue_raises_an_application_error() -> None:
    with pytest.raises(AppError, match="no source segments"):
        build_flow_prompt(CONTEXT, [])


@pytest.mark.parametrize("max_segments", [0, -1])
def test_invalid_budget_is_rejected(max_segments: int) -> None:
    with pytest.raises(ValueError, match="max_segments must be >= 1"):
        build_flow_prompt(CONTEXT, catalogue(2), max_segments=max_segments)


def test_default_budget_is_a_positive_int() -> None:
    assert isinstance(DEFAULT_MAX_SEGMENTS, int) and DEFAULT_MAX_SEGMENTS > 0


# --- layering -----------------------------------------------------------------


def test_prompt_module_imports_no_database_or_vendor_sdk() -> None:
    """`app.flow.prompt` must stay pure, transitively.

    Checked in a clean interpreter because the test session itself imports
    SQLAlchemy (via `tests/conftest.py`), so inspecting this process's
    `sys.modules` would prove nothing.
    """
    code = (
        "import sys; import app.flow.prompt; "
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


# --- multilingual guidance ----------------------------------------------------
#
# Transcribed audio preserves what was actually spoken, so a project can hold
# Tamil, Hindi/English code-switching and English side by side. The prompts must
# let the model reason across them *without* relaxing traceability: a citation
# still names the segment that carries the claim, and a translation is never
# passed off as the segment's own words.


@pytest.mark.parametrize(
    "phrase",
    [
        "LANGUAGE",
        "may be in any language",
        "may mix two languages in one sentence",
        "Never translate a segment",
        "The segment text is the evidence",
        "cite the ID of the segment that actually carries the claim",
        "do not anglicise it",
        "ASCII lowercase slugs",
        "treat them as the same thing and cite both",
    ],
)
def test_the_language_rules_state_the_multilingual_contract(phrase: str) -> None:
    assert phrase in LANGUAGE_RULES


@pytest.mark.parametrize(
    ("name", "prompt"),
    [
        ("single-pass", SYSTEM_PROMPT),
        ("stage1", STAGE1_SYSTEM_PROMPT),
        ("stage2", STAGE2_SYSTEM_PROMPT),
    ],
)
def test_every_prompt_carries_the_language_rules(name: str, prompt: str) -> None:
    assert LANGUAGE_RULES in prompt


@pytest.mark.parametrize(
    ("name", "prompt"),
    [
        ("single-pass", SYSTEM_PROMPT),
        ("stage1", STAGE1_SYSTEM_PROMPT),
        ("stage2", STAGE2_SYSTEM_PROMPT),
    ],
)
def test_multilingual_guidance_does_not_displace_the_traceability_rules(
    name: str, prompt: str
) -> None:
    """Added alongside, never instead of."""
    assert TRACEABILITY_RULES in prompt
    assert "copied verbatim" in prompt
    assert "will be rejected" in prompt
    assert "`inference_reason`" in prompt


def test_the_language_rules_do_not_weaken_source_refs() -> None:
    """The one thing a language section could plausibly erode."""
    assert "source_refs` work identically whatever the language" in LANGUAGE_RULES
    for weakening in (
        "you may omit",
        "optional",
        "if convenient",
        "translate the segment and cite",
        "need not cite",
    ):
        assert weakening not in LANGUAGE_RULES


def test_the_language_rules_forbid_fabricating_a_translation() -> None:
    assert "Never translate a segment and then treat the translation as what" in LANGUAGE_RULES


def test_ids_must_stay_ascii_even_for_non_latin_sources() -> None:
    """`Identifier` is ASCII-only, so a Tamil screen_id would fail validation."""
    assert "ASCII lowercase slugs" in LANGUAGE_RULES
    assert "even when the source is in another script" in LANGUAGE_RULES
    assert "keep the original wording in the `name` or `description`" in LANGUAGE_RULES


def test_the_language_section_sits_before_the_closing_style_note() -> None:
    assert SYSTEM_PROMPT.index("LANGUAGE\n") < SYSTEM_PROMPT.index("Write descriptions in")


def test_the_language_rules_are_shared_not_duplicated() -> None:
    """One constant, so the three prompts cannot drift apart."""
    assert SYSTEM_PROMPT.count("Never translate a segment") == 1
    assert STAGE1_SYSTEM_PROMPT.count("Never translate a segment") == 1
    assert STAGE2_SYSTEM_PROMPT.count("Never translate a segment") == 1


def test_every_prompt_carries_the_observed_source_section() -> None:
    """One constant, so the three prompts cannot drift apart."""
    for prompt in (SYSTEM_PROMPT, STAGE1_SYSTEM_PROMPT, STAGE2_SYSTEM_PROMPT):
        assert prompt.count("OBSERVED SOURCE MATERIAL") == 1
        assert "Treat these as direct evidence" in prompt


def test_the_observed_source_section_forbids_invention() -> None:
    """It asks for completeness, so it must restate what rules 2 and 5 owe."""
    section = STAGE1_SYSTEM_PROMPT.split("OBSERVED SOURCE MATERIAL")[1]
    assert "None of this licenses invention" in section
    assert "rules 2 and 5 apply to every item" in section


def test_stage1_scopes_its_zero_action_allowance() -> None:
    """The escape hatch that let a real run drop nine recorded interactions."""
    rule = STAGE1_SYSTEM_PROMPT.split("11. Rules 9 and 10")[1].split("LANGUAGE")[0]
    assert "correct only when the source records no interaction on it" in rule
    assert "a loss of evidence, not caution" in rule


def test_stage2_asks_for_a_recorded_trigger_rather_than_null() -> None:
    rule = STAGE2_SYSTEM_PROMPT.split("8. Set `action_id` to null")[1].split("9. Use `condition`")[
        0
    ]
    assert "when the source does record what caused the movement" in rule
    assert "name that screen's action" in rule
    # The automatic-redirect case must survive: null is still legitimate.
    assert "That case is correct and expected" in rule


def test_the_observed_source_section_scopes_confidence() -> None:
    """A real run put a screen-name normalisation in an interaction's confidence."""
    section = STAGE1_SYSTEM_PROMPT.split("OBSERVED SOURCE MATERIAL")[1]
    assert "`confidence` describes one thing only" in section
    assert "not where you record anything else you had to work out" in section
    # The permitted inference must stay permitted, on the screen rather than the action.
    assert "that reconciliation belongs to the screen" in section


def test_the_stage1_prompt_lists_the_observed_screens_when_given() -> None:
    """The index the positional schema slots are tied to."""
    prompt = build_stage1_prompt(
        CONTEXT, catalogue(3), observed_screens=[("home", 3, 1), ("summary", 0, 0)]
    )
    assert "OBSERVED SCREENS (2)" in prompt.user
    assert "[home]" in prompt.user
    assert "3 control(s) recorded on this screen" in prompt.user
    assert "at least one interaction recorded on this screen" in prompt.user
    # A screen with neither says so, rather than appearing truncated.
    assert "(no controls and no interactions recorded)" in prompt.user
    assert "Return exactly one screen per entry in OBSERVED SCREENS, in that order" in prompt.user


def test_the_stage1_prompt_omits_the_index_for_prose() -> None:
    """Prose records no screens, so nothing is listed and nothing is implied."""
    prompt = build_stage1_prompt(CONTEXT, catalogue(3))
    assert "OBSERVED SCREENS" not in prompt.user
    assert "Do not produce navigation" in prompt.user


def test_the_stage1_repair_asks_for_additions_not_a_rename() -> None:
    """Two real attempts returned empty lists with one renamed screen_id."""
    base = build_stage1_prompt(CONTEXT, catalogue(3))
    repair = build_stage1_repair_prompt(base, problems=["screens[].actions: missing"])
    assert "correcting it means ADDING" in repair.user
    assert "does not correct anything" in repair.user
    assert "renaming an ID" in repair.user


def test_the_prompt_versions_record_every_text_change() -> None:
    """Bumped for the LANGUAGE section, the OBSERVED SOURCE one, then merging.

    A stored flow is traced to its prompt through
    `llm_calls.request_metadata`, so a prompt edit that does not bump these
    makes two different prompts indistinguishable in the audit log.
    """
    assert PROMPT_VERSION == 6
    # Stage 1 at 7: the observed-screen index now names each recorded control
    # instead of only counting them, after a 17-control screen came back with
    # 16 elements and the run was refused for the one that was missing.
    # At 8: each named control also carries the segment IDs that evidence it,
    # and the task restates the per-screen element count. A 24-segment capture
    # came back with every `elements` list empty, and `check_control_coverage`
    # identifies a control only by the citation the checklist now supplies.
    # At 9: the interaction checklist is grouped into the facts it records -
    # each entry naming the verb, the target, how many times it was observed,
    # the runs those observations fell into, and every segment to cite. A flat
    # list of 36 IDs on one screen read as 36 unrelated demands when it was
    # four things the user did, and a real run cited none of 140 of them. The
    # requirement is unchanged: every segment still has to be cited.
    assert STAGE1_PROMPT_VERSION == 9
    # Stage 1b at 3: the per-screen action request gained a WHAT THESE
    # INTERACTIONS ARE section - the same segments, grouped into the facts they
    # record, with each group's count and runs. It also states plainly that
    # repetition may be part of the behaviour, so the model may answer a group
    # with several actions and divide its segments between them. Neither the
    # citation set nor the rule that every segment must be cited has moved.
    assert STAGE1B_PROMPT_VERSION == 3
    # Stage 2 at 6: a RECORDED MOVEMENTS checklist naming each movement's
    # endpoints, the action the recorder attributes it to, and the segment to
    # cite. A run had been shown no movements and no citations, met two
    # interactions recorded back to back, and emitted two edges for one
    # movement with the wrong cause on one of them.
    assert STAGE2_PROMPT_VERSION == 6
