"""Test-generation prompt construction (M5, step 4).

Three things are worth pinning about a prompt module: that it is deterministic,
that the rule blocks it shares with M3 are *the same objects* rather than
copies, and that the budget cap is a hard failure. The prompt's wording is
pinned only where a contract depends on it — `PROMPT_VERSION`, the presence of
each block, and the closed sets the model must pick IDs from.

No provider is constructed and no call is made: this module has no provider
seam at all yet, and one test asserts that.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from app.core.errors import AppError
from app.flow import prompt as flow_prompt
from app.schemas.enums import QATestCategory
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.testgen.prompt import (
    DEFAULT_MAX_SEGMENTS,
    DEFAULT_SUITE_LIMITS,
    PROMPT_VERSION,
    REFERENCE_SCREEN_COUNT,
    SYSTEM_PROMPT,
    TEST_SUITE_RULES,
    PromptContext,
    SuiteLimits,
    TestGenPrompt,
    build_suite_continuation_prompt,
    build_test_suite_prompt,
    build_test_suite_repair_prompt,
    render_approved_flow,
    system_prompt,
)
from tests.factories import valid_flow_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def flow() -> Flow:
    return Flow.model_validate(valid_flow_data())


@pytest.fixture
def context() -> PromptContext:
    return PromptContext(
        project_name="Authentication Screens",
        project_description="Sign-in and recovery",
        website_name="ShopSphere",
        website_base_url="https://shopsphere.test",
    )


def segment(ordinal: int, text: str, **kwargs: object) -> SourceSegment:
    return SourceSegment.model_validate(
        {
            "segment_id": f"seg_abc123_{ordinal:04d}",
            "text": text,
            "source_type": "pdf",
            "ordinal": ordinal,
            **kwargs,
        }
    )


@pytest.fixture
def segments() -> list[SourceSegment]:
    return [
        segment(1, "The login screen has an email field and a password field."),
        segment(2, "A malformed email shows 'Enter a valid email'."),
        segment(3, "Five failed attempts lock the account for 15 minutes."),
    ]


def build(context: PromptContext, flow: Flow, segments: list[SourceSegment]) -> TestGenPrompt:
    return build_test_suite_prompt(context, flow, segments)


# --- version -----------------------------------------------------------------------


def test_prompt_version_is_bumped_by_every_instruction_change() -> None:
    """Bumped by every fix, so a stored suite names the prompt that made it.

    22 adds the TEST ENVIRONMENT section and the sentence in rule 21 that points
    at it. The sentence is what moves the version: it is in the system prompt on
    every call, so every run now asks for something different. A section that
    only appeared sometimes would not have justified the bump — which is exactly
    why `DIRECTIVES_HEADING` kept version 21.
    """
    assert PROMPT_VERSION == 24


def test_the_built_prompt_carries_the_version(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    assert build(context, flow, segments).prompt_version == PROMPT_VERSION


def test_the_version_is_its_own_counter_not_the_flow_prompts() -> None:
    """Separate text, separate reasons to change, separate counters.

    Asserted structurally rather than by inequality. The two numbers collided
    at 6 while both prompts had been revised six times, and they no longer do
    — but neither fact is what makes them separate counters, and a test that
    demanded they differ would have failed on the old coincidence while
    proving nothing. They are independent because they are *declared*
    independently, not because they currently disagree.
    """
    source = (PROJECT_ROOT / "app" / "testgen" / "prompt.py").read_text(encoding="utf-8")

    assert f"\nPROMPT_VERSION = {PROMPT_VERSION}\n" in source, "declared here"
    assert "flow_prompt.PROMPT_VERSION" not in source
    # The import block from the flow prompt must not pull the constant in,
    # which is the only way the two could silently become one counter.
    flow_imports = source.split("from app.flow.prompt import", 1)[1].split(")", 1)[0]
    assert "PROMPT_VERSION" not in flow_imports
    assert hasattr(flow_prompt, "PROMPT_VERSION"), "the flow prompt owns its own"


# --- the shared rule blocks are shared, not copied ---------------------------------


def test_the_traceability_rules_are_the_flow_modules_own_object() -> None:
    """Identity, not equality: a copy could drift, the same object cannot."""
    from app.testgen import prompt as testgen_prompt

    assert testgen_prompt.TRACEABILITY_RULES is flow_prompt.TRACEABILITY_RULES


def test_the_language_rules_are_the_flow_modules_own_object() -> None:
    from app.testgen import prompt as testgen_prompt

    assert testgen_prompt.LANGUAGE_RULES is flow_prompt.LANGUAGE_RULES


def test_the_system_prompt_carries_the_traceability_rules_verbatim() -> None:
    assert flow_prompt.TRACEABILITY_RULES in SYSTEM_PROMPT


def test_the_system_prompt_carries_the_language_rules_verbatim() -> None:
    """A Hinglish or Tamil transcript must be reasoned over, not translated."""
    assert flow_prompt.LANGUAGE_RULES in SYSTEM_PROMPT
    assert "Never translate a segment" in SYSTEM_PROMPT


def test_the_system_prompt_carries_the_test_rules() -> None:
    assert TEST_SUITE_RULES in SYSTEM_PROMPT


def test_the_observed_source_rules_are_deliberately_absent() -> None:
    """They tell a *reconstruction* how to read a walkthrough capture."""
    assert flow_prompt.OBSERVED_SOURCE_RULES not in SYSTEM_PROMPT


def test_the_test_rules_continue_the_traceability_numbering() -> None:
    """`TRACEABILITY_RULES` owns 1-5, so the test rules start at 6."""
    assert TEST_SUITE_RULES.splitlines()[2].startswith("6. ")
    assert "\n5. " in flow_prompt.TRACEABILITY_RULES
    # ... and nothing in the test block reuses a number the shared block owns.
    assert "\n1. " not in TEST_SUITE_RULES


def test_the_system_prompt_states_both_output_fields() -> None:
    assert "qa —" in SYSTEM_PROMPT
    assert "developer —" in SYSTEM_PROMPT


def test_the_system_prompt_says_citations_name_segments_not_screens() -> None:
    assert "every citation you make names a segment, never a screen" in SYSTEM_PROMPT


def test_the_test_rules_state_suite_wide_test_id_uniqueness() -> None:
    """The contract validator enforces it; the prompt must ask for it."""
    assert "unique across the WHOLE suite" in TEST_SUITE_RULES


def test_the_test_rules_close_the_screen_id_set() -> None:
    assert "must name a screen listed in the APPROVED FLOW" in TEST_SUITE_RULES


def test_the_test_rules_require_at_least_one_step_per_qa_case() -> None:
    """The floor `app.llm.gemini` cannot send, so the prose has to carry it.

    `app.schemas.testing.QATestCase` declares `steps` with `min_length=1`, but
    that becomes `minItems`, which `gemini_response_schema` strips — so the
    decoder never sees it and a live run returned six cases with `"steps": []`.
    Pydantic rejects them on parse, which at a one-call budget costs the whole
    run, so the requirement must be *asked* for, not only enforced.
    """
    assert "**Every QA case has at least one step.**" in TEST_SUITE_RULES
    assert '`"steps": []` is forbidden' in TEST_SUITE_RULES
    assert "rejects the WHOLE suite" in TEST_SUITE_RULES
    # And it reaches the model, not just the module.
    assert "**Every QA case has at least one step.**" in SYSTEM_PROMPT


def test_the_case_shape_states_the_step_floor_beside_the_ceiling() -> None:
    """Rule 15 stated the ceiling three times and the floor nowhere.

    The same asymmetry version 4 fixed for the `developer` section: a model
    given six maximums and no minimum writes to whichever bound it was shown.
    """
    assert "at least 1 and at most 6 `steps`" in SYSTEM_PROMPT
    assert "never an empty `steps` array" in SYSTEM_PROMPT


# --- the flow is rendered as a closed catalogue ------------------------------------


def test_every_screen_is_rendered_with_its_id(flow: Flow) -> None:
    rendered = render_approved_flow(flow)
    for screen in flow.screens:
        assert f"[{screen.screen_id}]" in rendered
        assert screen.name in rendered


def test_elements_actions_and_validations_are_rendered(flow: Flow) -> None:
    rendered = render_approved_flow(flow)
    assert "email: Email (text_input, required=True)" in rendered
    assert "validation: Must be a valid email address — message: Enter a valid email" in rendered
    assert "submit-login: Click Sign in — outcome: Credentials are verified" in rendered
    # An element the source was silent about `required` for renders without it.
    assert "submit: Sign in (button)" in rendered


def test_a_screen_with_no_elements_says_so_rather_than_being_listed_bare(
    flow: Flow,
) -> None:
    """An empty list is precisely where a model invents.

    The `dashboard` screen of the fixture declares neither, which is the case
    this renders explicitly rather than leaving the model to guess.
    """
    assert flow.screens[1].elements == [] and flow.screens[1].actions == []
    rendered = render_approved_flow(flow)

    assert "(no elements declared on this screen)" in rendered
    assert "(no actions declared on this screen)" in rendered


def test_navigation_and_flow_rules_are_rendered(flow: Flow) -> None:
    rendered = render_approved_flow(flow)
    assert "login -> dashboard" in rendered
    assert "https-only" in rendered


def test_screen_scoped_rules_are_rendered_under_their_screen(flow: Flow) -> None:
    assert "rule lockout:" in render_approved_flow(flow)


def test_rendering_the_flow_is_deterministic(flow: Flow) -> None:
    assert render_approved_flow(flow) == render_approved_flow(flow)


def test_an_optional_field_the_source_was_silent_on_is_not_invented() -> None:
    data = valid_flow_data()
    data["description"] = None
    data["entry_screen_id"] = None
    rendered = render_approved_flow(Flow.model_validate(data))

    assert "Description:" not in rendered
    assert "Entry screen:" not in rendered


# --- the built prompt --------------------------------------------------------------


def test_the_user_prompt_has_all_four_sections(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    user = build(context, flow, segments).user
    for section in ("APPLICATION CONTEXT", "APPROVED FLOW", "SOURCE SEGMENTS (3)", "TASK"):
        assert section in user


def test_the_sections_are_in_that_order(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    user = build(context, flow, segments).user
    positions = [
        user.index(section)
        for section in ("APPLICATION CONTEXT", "APPROVED FLOW", "SOURCE SEGMENTS", "TASK")
    ]
    assert positions == sorted(positions)


# --- the TASK line states the coverage requirement --------------------------------
#
# These pin the regression the per-screen redesign left behind: the TASK line
# still read the removed suite-wide `limits.qa` / `limits.developer` /
# `limits.total` attributes, so every build raised `AttributeError` before a
# provider was ever reached. The numbers are asserted as the model reads them —
# as text in the user prompt — because a `SuiteLimits` the prompt never states
# is a limit only the service knows about.
#
# The fixture flow has two screens, so at the defaults the arithmetic is
# 2 x 5 = 10 QA cases required and 2 x 8 = 16 allowed.


def test_the_task_line_states_the_per_screen_qa_minimum(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """The binding requirement, named per screen rather than per suite."""
    user = build(context, flow, segments).user

    assert "Every screen in the APPROVED FLOW needs at least 5 QA cases" in user
    assert "This flow has 2 screens" in user
    assert "counts for a screen only when its `screen_id` names that screen" in user


def test_the_task_line_computes_the_minimum_qa_count_for_this_flow(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """The suite minimum is derived from the flow, and the sum is shown."""
    user = build(context, flow, segments).user

    assert "at least 10 QA cases" in user
    assert "(2 screens x 5)" in user


def test_the_task_line_states_the_developer_minimum_as_its_own_floor(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """Developer cases are a separate category, not part of the QA count."""
    user = build(context, flow, segments).user

    assert "Developer cases are a separate section with its own floor" in user
    assert "at least 1 developer case" in user
    assert "no QA case counts towards it" in user
    assert "both `qa` and `developer` must be non-empty" in user


def test_the_task_line_states_every_maximum(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """All of them, including the per-case shapes the service also enforces."""
    user = build(context, flow, segments).user

    assert "at most 8 QA cases for any one screen" in user
    assert "(16 across this flow's 2 screens)" in user
    assert "at most 12 developer cases" in user
    assert "at most 100 cases in total" in user
    assert "at most 6 `steps` in a QA case" in user
    assert "at most 5 `assertions` in a developer case" in user


def test_the_task_line_states_the_minimum_one_step_requirement(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """Beside the maximums, where version 7 stated only the ceiling."""
    user = build(context, flow, segments).user

    assert "**Every QA case needs at least one step.**" in user
    assert "`steps` is never `[]` and never omitted" in user


def test_the_task_line_names_no_suite_wide_qa_cap(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """The replaced design: one absolute QA number, whatever the screen count.

    24 QA cases satisfied it whether they covered eleven screens or one, which
    is the whole reason it went. A cap stated without a screen count would
    license exactly that again.
    """
    user = build(context, flow, segments).user

    assert "At most 24 QA cases" not in user
    assert "at most 36 in total" not in user


def test_the_task_line_demands_grounding_in_the_flow_and_cited_segments(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """Coverage is owed per screen, but never bought by inventing behaviour."""
    user = build(context, flow, segments).user

    assert "grounded in what the APPROVED FLOW and the SOURCE SEGMENTS" in user
    assert "cite in `source_refs` the segments the case rests on" in user
    assert "write no case for behaviour neither source states" in user


def test_the_task_line_follows_the_limits_it_was_given(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """Configured limits, not the defaults, reach the model as numbers."""
    limits = SuiteLimits(
        min_qa_per_screen=3,
        max_qa_per_screen=4,
        min_developer=2,
        max_developer=6,
        max_total=40,
        max_qa_steps=3,
        max_developer_assertions=2,
    )

    prompt = build_test_suite_prompt(context, flow, segments, limits=limits)

    assert prompt.limits == limits
    assert "needs at least 3 QA cases" in prompt.user
    assert "at least 6 QA cases" in prompt.user
    assert "(2 screens x 3)" in prompt.user
    assert "at least 2 developer case" in prompt.user
    assert "at most 4 QA cases for any one screen" in prompt.user
    assert "(8 across this flow's 2 screens)" in prompt.user
    assert "at most 6 developer cases" in prompt.user
    assert "at most 40 cases in total" in prompt.user
    assert "at most 3 `steps`" in prompt.user
    assert "at most 2 `assertions`" in prompt.user
    assert "at least 10 QA cases" not in prompt.user


def test_the_context_is_rendered(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    user = build(context, flow, segments).user
    assert "Application: ShopSphere (https://shopsphere.test)" in user
    assert "Testing scope: Authentication Screens" in user
    assert "Scope description: Sign-in and recovery" in user


def test_a_context_with_only_a_project_name_renders_only_that(
    flow: Flow, segments: list[SourceSegment]
) -> None:
    prompt = build_test_suite_prompt(PromptContext(project_name="Checkout"), flow, segments)
    assert "Testing scope: Checkout" in prompt.user
    assert "Application:" not in prompt.user
    assert "Scope description:" not in prompt.user


def test_every_segment_reaches_the_catalogue_with_its_id_and_text(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    user = build(context, flow, segments).user
    for source in segments:
        assert f"[{source.segment_id}]" in user
        assert source.text in user


def test_segment_text_is_reproduced_exactly(context: PromptContext, flow: Flow) -> None:
    """It is the evidence a `source_ref` points at, so it is never rewritten."""
    original = "Refresh fail  login again, but safe form state preserve. Neha — QA Tester"
    prompt = build_test_suite_prompt(context, flow, [segment(1, original)])
    assert original in prompt.user


def test_non_ascii_segment_text_survives_prompt_construction(
    context: PromptContext, flow: Flow
) -> None:
    """The language rules are worthless if the catalogue mangles the script."""
    devanagari = "चेकआउट पेज पर टोकन expire हो गया"
    tamil = "ஆர்டர் உறுதிப்படுத்தல் பக்கம்"
    prompt = build_test_suite_prompt(context, flow, [segment(1, devanagari), segment(2, tamil)])
    assert devanagari in prompt.user
    assert tamil in prompt.user


def test_the_catalogue_is_in_deterministic_order_whatever_the_caller_passed(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    forward = build(context, flow, segments)
    backward = build(context, flow, list(reversed(segments)))

    assert forward.user == backward.user
    assert forward.segment_ids == backward.segment_ids


def test_segment_ids_are_recorded_in_rendered_order(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    prompt = build(context, flow, segments)
    assert prompt.segment_ids == (
        "seg_abc123_0001",
        "seg_abc123_0002",
        "seg_abc123_0003",
    )
    assert prompt.segment_count == 3


def test_the_screen_ids_record_the_closed_set(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    prompt = build(context, flow, segments)
    assert prompt.screen_ids == tuple(screen.screen_id for screen in flow.screens)
    assert prompt.screen_ids == ("login", "dashboard")


def test_the_whole_prompt_is_byte_identical_across_builds(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    first, second = build(context, flow, segments), build(context, flow, segments)
    assert (first.system, first.user) == (second.system, second.user)


def test_the_system_prompt_is_the_cached_render_for_this_flows_screen_count(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """Identity, not just equality: `system_prompt` is cached on its arguments.

    The system prompt states the per-screen coverage arithmetic, so it is
    rendered per screen count rather than once. `SYSTEM_PROMPT` is that render
    at `REFERENCE_SCREEN_COUNT`, and this two-screen flow gets its own — the
    same object the module-level function hands back for the same arguments.
    """
    built = build(context, flow, segments).system

    assert built is system_prompt(DEFAULT_SUITE_LIMITS, len(flow.screens))
    assert SYSTEM_PROMPT is system_prompt(DEFAULT_SUITE_LIMITS, REFERENCE_SCREEN_COUNT)


def test_segment_attributes_reach_the_catalogue(context: PromptContext, flow: Flow) -> None:
    """Page, timing and speaker are how a reviewer finds the cited evidence."""
    timed = segment(
        4,
        "Payment stale total rebuild hoga.",
        page=10,
        start_time=63.0,
        end_time=70.5,
        metadata={"speaker": "Ravi"},
    )
    user = build_test_suite_prompt(context, flow, [timed]).user
    assert "page 10" in user
    assert "00:01:03-00:01:10" in user
    assert "speaker Ravi" in user


# --- the budget cap is a hard failure ---------------------------------------------


def test_no_segments_is_a_refusal(context: PromptContext, flow: Flow) -> None:
    with pytest.raises(AppError) as exc:
        build_test_suite_prompt(context, flow, [])

    assert "no source segments" in exc.value.message
    assert exc.value.details == {"project_name": "Authentication Screens"}


def test_too_many_segments_raises_rather_than_dropping_any(
    context: PromptContext, flow: Flow
) -> None:
    """Truncating the evidence would break traceability silently."""
    many = [segment(i, f"Requirement {i}.") for i in range(1, 7)]
    with pytest.raises(AppError) as exc:
        build_test_suite_prompt(context, flow, many, max_segments=5)

    assert "too many source segments" in exc.value.message
    assert exc.value.details == {
        "segment_count": 6,
        # The split, so a refusal says which half of the catalogue overran: the
        # cap counts directives too, and "6 segments" alone would not reveal
        # whether the evidence or the directive policy caused it.
        "cited_segment_count": 6,
        "directive_segment_count": 0,
        "max_segments": 5,
        "project_name": "Authentication Screens",
    }


def test_exactly_the_cap_is_allowed(context: PromptContext, flow: Flow) -> None:
    many = [segment(i, f"Requirement {i}.") for i in range(1, 6)]
    assert build_test_suite_prompt(context, flow, many, max_segments=5).segment_count == 5


def test_a_nonsensical_cap_is_a_programming_error(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    with pytest.raises(ValueError, match="max_segments must be >= 1"):
        build_test_suite_prompt(context, flow, segments, max_segments=0)


def test_the_default_cap_matches_the_flow_paths(context: PromptContext) -> None:
    assert DEFAULT_MAX_SEGMENTS == flow_prompt.DEFAULT_MAX_SEGMENTS == 400


# --- the repair prompt -------------------------------------------------------------


def test_the_repair_prompt_resends_the_whole_original(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """The seam is single-shot, so the catalogue and flow must be resent."""
    prompt = build(context, flow, segments)
    repair = build_test_suite_repair_prompt(prompt, problems=["qa[0] carries no source_refs"])

    assert repair.user.startswith(prompt.user)
    assert "APPROVED FLOW" in repair.user
    assert "seg_abc123_0001" in repair.user


def test_the_repair_prompt_keeps_the_version_and_the_closed_sets(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    prompt = build(context, flow, segments)
    repair = build_test_suite_repair_prompt(prompt, problems=["something"])

    assert repair.system is prompt.system
    assert repair.prompt_version == prompt.prompt_version
    assert repair.segment_count == prompt.segment_count
    assert repair.segment_ids == prompt.segment_ids
    assert repair.screen_ids == prompt.screen_ids


def test_the_repair_prompt_lists_every_problem(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    repair = build_test_suite_repair_prompt(
        build(context, flow, segments),
        problems=["qa[0] carries no source_refs", "developer[0] cites seg_abc123_9999"],
    )
    assert "- qa[0] carries no source_refs" in repair.user
    assert "- developer[0] cites seg_abc123_9999" in repair.user


def test_the_repair_prompt_shows_the_rejected_artifact_when_there_is_one(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """So the problem paths resolve to something the model can see."""
    repair = build_test_suite_repair_prompt(
        build(context, flow, segments),
        problems=["qa[0] carries no source_refs"],
        previous_json='{"qa": []}',
    )
    assert "This is the test suite you returned last time:" in repair.user
    assert '{"qa": []}' in repair.user


def test_the_repair_prompt_omits_the_artifact_when_there_was_none(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    repair = build_test_suite_repair_prompt(
        build(context, flow, segments), problems=["the response was not valid JSON"]
    )
    assert "This is the test suite you returned last time" not in repair.user


def test_the_repair_instruction_restates_every_rule_a_repair_can_break(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    repair = build_test_suite_repair_prompt(build(context, flow, segments), problems=["something"])
    for clause in (
        "at least one",
        "at least one step",
        "inference_reason",
        "unique across the whole suite",
        "must still name a screen of the APPROVED FLOW",
    ):
        assert clause in repair.user


def test_the_repair_instruction_requires_at_least_one_step_per_qa_case(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """A repair re-emits the whole suite, so it can reintroduce the defect.

    The repair prompt resends the original user prompt, which now carries the
    floor — but it also restates the rules that survive a correction, and a
    rule missing from that list is one the model may read as settled.
    """
    repair = build_test_suite_repair_prompt(
        build(context, flow, segments), problems=["qa[20].steps: must not be empty"]
    )

    assert "every QA case still needs at least one step and `steps` is never `[]`" in repair.user


def test_a_repair_with_nothing_to_fix_is_a_programming_error(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    with pytest.raises(ValueError, match="at least one problem"):
        build_test_suite_repair_prompt(build(context, flow, segments), problems=[])


# --- layering ----------------------------------------------------------------------


def test_prompt_module_imports_no_database_or_vendor_sdk() -> None:
    """Checked in a clean interpreter: this session already imports SQLAlchemy."""
    code = (
        "import sys; import app.testgen.prompt; "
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


def test_the_module_has_no_provider_seam_yet() -> None:
    """Step 4 builds prompts and nothing else: nothing here can call out.

    Checked against the module's *import* statements, not its prose: the
    docstring names `generate_structured` to say what the prompt is eventually
    handed to, and a grep over the whole file would catch that sentence.
    """
    import ast

    from app.testgen import prompt as testgen_prompt

    tree = ast.parse(Path(testgen_prompt.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    assert not {name for name in imported if name.startswith("app.llm")}
    assert not {
        name
        for name in imported
        if name.split(".")[0] in {"anthropic", "google", "openai", "sqlalchemy", "fastapi"}
    }


def test_the_flow_prompt_module_is_unmodified() -> None:
    """M3 is frozen: its prompt version and rule blocks are untouched."""
    assert flow_prompt.PROMPT_VERSION == 6
    assert flow_prompt.TRACEABILITY_RULES.startswith("TRACEABILITY RULES (mandatory)")
    assert flow_prompt.LANGUAGE_RULES.startswith("LANGUAGE")


# --- v16: the category vocabulary, and the evidence the flow rests on -------------
#
# Two gaps, both measured. Rule 11 named six kinds of case while `category`
# carries nineteen, so twelve were reachable only by a model that read the enum
# and guessed when each applied; and the rendered flow carried no segment IDs at
# all, so the model had to re-derive which segment each screen, validation and
# rule rested on from the separately rendered segment text - while `source_refs`
# on every generated case is required to cite exactly those.


def test_the_rules_name_every_category_the_schema_accepts() -> None:
    """All nineteen, so none is reachable only by guessing from the enum."""
    named = {category for category in QATestCategory if category.value in TEST_SUITE_RULES.lower()}

    assert named == set(QATestCategory), sorted(c.value for c in set(QATestCategory) - named)


def test_the_rules_say_to_assess_applicability_rather_than_force_categories() -> None:
    """The guardrail forbids mechanically forcing every category in.

    So the instruction has to carry both halves: decide which apply, and write
    no case for a category the flow gives no basis for. The second half without
    the first produces a thin suite; the first without the second produces
    invented performance and accessibility cases.
    """
    assert "Decide which categories apply to THIS flow" in TEST_SUITE_RULES
    assert "Force no category the flow gives no basis for" in TEST_SUITE_RULES
    assert "Omitting an unsupported category is correct, not a gap" in TEST_SUITE_RULES
    # And each category is tied to the thing that earns it, not left as a menu.
    assert "a declared validation earns a validation or edge case" in TEST_SUITE_RULES


def test_the_rules_ask_for_what_the_coverage_gate_measures() -> None:
    """The prompt and `behaviour_coverage` must agree, or the gate is a trap.

    `app.testgen.analysis.behaviour_coverage` reports a validation or rule that
    no case tries to violate. A prompt that never asked for those cases would
    make that finding a surprise rather than a lapse, so the instruction is
    stated here and the check is the measurement of it.
    """
    assert (
        "**Every declared validation and rule earns a case that tries to "
        "violate it**" in TEST_SUITE_RULES
    )
    assert "confirming the happy path does not test a constraint" in TEST_SUITE_RULES


def test_the_rendered_flow_cites_the_segments_each_part_rests_on(flow: Flow) -> None:
    """The mapping the prompt used to withhold.

    A case's `source_refs` must cite the segments the flow cites, and until v16
    the flow block named none of them.
    """
    rendered = render_approved_flow(flow)

    for screen in flow.screens:
        for ref in screen.source_refs:
            assert ref.segment_id in rendered
    assert "[evidence: seg-002]" in rendered, "the email element's own segment"


def test_an_inferred_constraint_is_rendered_as_inferred_with_its_reason(
    flow: Flow,
) -> None:
    """Explicit and inferred are not the same evidence, and now read differently.

    A case asserting a deterministic outcome for a constraint the
    reconstruction *inferred* asserts something no source states - which is
    what rule 12 and the `exploratory` category exist for. The model could not
    previously tell the two apart.
    """
    rendered = render_approved_flow(flow)

    assert "(inferred - Password policy section applies to login)" in rendered
    assert "(inferred - Implied by the security policy)" in rendered
    # An explicitly evidenced part carries no such marker.
    assert "seg-002 (inferred" not in rendered


def test_a_constraint_citing_no_segment_says_so(flow: Flow) -> None:
    """Silence is worth stating for a rule, which is what a case must be wary of."""
    data = valid_flow_data()
    data["screens"][0]["rules"][0]["source_refs"] = []
    bare = Flow.model_validate(data)

    assert "[no segment cited]" in render_approved_flow(bare)
    # Structural parts stay quiet, so the catalogue does not fill with it.
    assert render_approved_flow(flow).count("[no segment cited]") == 0


def test_a_withdrawn_segment_is_never_offered_as_a_citable_id(flow: Flow) -> None:
    """The defect this nearly introduced, pinned.

    A flow is immutable, so it goes on citing a segment whose document has since
    been deleted, while the catalogue narrows to what still exists. Printing the
    withdrawn ID would show the model an identifier it is told to cite and
    cannot - the suite would fail traceability with `unknown_segment`, a paid
    call lost to a prompt defect.
    """
    citable = {ref.segment_id for ref in flow.iter_source_refs() if ref.segment_id != "seg-005"}

    rendered = render_approved_flow(flow, citable=citable)

    assert "seg-005" not in rendered
    assert "evidence withdrawn - segment no longer in the catalogue" in rendered
    # Everything still in the catalogue is still named.
    assert "seg-002" in rendered


def test_the_built_prompt_only_offers_segments_it_renders(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """The builder wires the filter, not just the renderer.

    `app.testgen.service` selects the flow's own cited segments; when one has
    been deleted the catalogue is smaller than what the flow cites, and the
    prompt must reflect the smaller set.
    """
    kept = [segment for segment in segments if segment.segment_id != segments[-1].segment_id]
    withdrawn = segments[-1].segment_id

    prompt = build_test_suite_prompt(context, flow, kept)

    assert withdrawn not in prompt.user
    for segment in kept:
        assert segment.segment_id in prompt.user


# --- continuation: asking for the rest of a suite that was cut off -------------
#
# Not a repair. A live run on 2026-10-23 is why this exists: the generation went
# out at 40,000 tokens, the repair at 16,000, and the repair truncated at
# 15,983 — unrecoverable the moment it was sent, with every case it had written
# discarded. `app.flow.continuation` drives the parts; this is the prompt they
# are asked with.


def test_the_continuation_prompt_excludes_both_case_lists(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """Grouped, so the model is told which list each id came from.

    `test_id` is unique across the whole suite, so an id arriving in the other
    list is the same case moved rather than a new one — saying which list it
    came from is what makes that legible rather than inferred.
    """
    built = build_suite_continuation_prompt(
        build(context, flow, segments),
        already_returned={"qa": ["QA-001", "QA-002"], "developer": ["UT-001"]},
    )

    assert "DO NOT REPEAT (3 cases)" in built.user
    assert "In `qa`:" in built.user
    assert "- QA-001" in built.user
    assert "- QA-002" in built.user
    assert "In `developer`:" in built.user
    assert "- UT-001" in built.user


def test_the_continuation_prompt_does_not_call_the_answer_rejected(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """A repair says "that was wrong"; this says "that was cut off".

    The difference is the expensive one: told its truncated answer was rejected,
    a model resends the whole suite and runs out of room in the same place.
    """
    built = build_suite_continuation_prompt(
        build(context, flow, segments), already_returned={"qa": ["QA-001"]}
    )

    assert "REJECTED" not in built.user
    assert "CUT OFF" in built.user
    assert "Nothing is wrong with them" in built.user
    assert "ONLY the cases that are still missing" in built.user
    assert "Either list may be empty" in built.user


def test_the_continuation_prompt_keeps_the_flow_and_the_catalogue(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """The seam is single-shot: without them the model cannot cite or target."""
    original = build(context, flow, segments)
    built = build_suite_continuation_prompt(original, already_returned={"qa": ["QA-001"]})

    assert original.user in built.user
    assert built.system == original.system
    assert built.prompt_version == original.prompt_version
    assert built.segment_ids == original.segment_ids
    assert built.screen_ids == original.screen_ids
    assert built.limits == original.limits


def test_the_continuation_prompt_does_not_restate_the_size_limits(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """They bound the suite, not this request.

    A per-screen minimum repeated here reads as "produce that many more", on
    top of the cases already held. The limits are checked after the parts are
    merged, which is where they were always checked.
    """
    built = build_suite_continuation_prompt(
        build(context, flow, segments), already_returned={"qa": ["QA-001"]}
    )
    instruction = built.user.split("CONTINUE", 1)[1]

    # The suite-wide counts, and nothing else. Per-*case* rules are restated
    # on purpose — see the test below — so the check is specific to the
    # limits that bound the whole suite rather than any one case.
    assert "at most" not in instruction
    assert "cases for EVERY screen" not in instruction
    assert "in total" not in instruction
    assert "min_qa_per_screen" not in instruction


def test_the_continuation_prompt_still_demands_every_per_case_rule(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    """A continued case is held to what a first-pass case is held to.

    The rules that apply *per case* are the ones a new case can still break, so
    they are restated — unlike the suite-wide size limits above.
    """
    built = build_suite_continuation_prompt(
        build(context, flow, segments), already_returned={"qa": ["QA-001"]}
    )
    instruction = built.user.split("CONTINUE", 1)[1]

    assert "source_refs" in instruction
    assert "inference_reason" in instruction
    assert "screen_id" in instruction
    assert "unique across the whole suite" in instruction


def test_a_continuation_prompt_with_nothing_accepted_is_a_caller_bug(
    context: PromptContext, flow: Flow, segments: list[SourceSegment]
) -> None:
    with pytest.raises(ValueError, match="at least one returned case"):
        build_suite_continuation_prompt(
            build(context, flow, segments),
            already_returned={"qa": [], "developer": []},
        )
