"""The grouped interaction checklist, as the model receives it (F1, prompt half).

`SourceEvidence.interaction_groups` reduced 140 interaction observations to 45
requirements, but until this the model never saw them: both requests listed the
segments flat, so thirty-six IDs on one screen read as thirty-six unrelated
demands when they were four things the user did, one of them eighteen times. A
real run answered such a list by citing none of it.

Two requests now state the shape as well as the contents:

* **stage 1**, in the OBSERVED SCREENS index, so the screen's demand is legible
  while its screens are being declared;
* **stage 1b**, in a WHAT THESE INTERACTIONS ARE section, which is the call that
  actually returns actions.

**What is NOT changed is the requirement.** Every segment must still be cited,
and `check_interaction_coverage` is untouched - these tests assert that
alongside the rendering, because a prompt that implied otherwise would be worse
than the flat list it replaces.

**Repetition is presented as possibly meaningful.** Twelve clicks of one button
may have added twelve rows, so the request states the count and the runs and
says plainly that the model may answer one group with several actions, dividing
that group's segments between them. What it may never do is leave a segment out.

Every fixture is synthetic and generic: a verb, a role, a name and counts, all
from the recording. Nothing here knows what kind of application it describes.
"""

import pytest

from app.flow.completeness import check_interaction_coverage
from app.flow.prompt import (
    STAGE1_PROMPT_VERSION,
    STAGE1B_PROMPT_VERSION,
    FlowPromptContext,
    build_screen_actions_prompt,
    build_stage1_prompt,
    render_interaction_groups,
    render_observed_screens,
)
from tests.test_flow_evidence_aggregation import Walk, action, interaction_ids, screen

CONTEXT = FlowPromptContext(project_name="Some Application")


def repeated_walk() -> Walk:
    """One fact seven times in two runs, one fact once, one fact twice."""
    return (
        Walk()
        .screen("/", [("button", "Add row"), ("textbox", "Quantity"), ("button", "Save")])
        .act("/", "click", "button", "Add row", times=4)
        .act("/", "click", "button", "Save")
        .act("/", "click", "button", "Add row", times=3)
        .act("/", "fill", "textbox", "Quantity", times=2)
    )


def stage1_index(walk: Walk) -> str:
    evidence = walk.evidence()
    return render_observed_screens(
        evidence.screen_requirements(),
        evidence.interactions_by_screen(),
        evidence.controls_by_screen(),
        evidence.interaction_groups_by_screen(),
    )


def stage1b(walk: Walk) -> str:
    evidence = walk.evidence()
    recorded = [s for s in walk.segments() if s.metadata.get("observation_kind") == "action"]
    return build_screen_actions_prompt(
        CONTEXT,
        screen_id="s1",
        screen_name="A screen",
        elements=[("e1", "Add row"), ("e2", "Save"), ("e3", "Quantity")],
        interactions=recorded,
        groups=evidence.interaction_groups,
    ).user


# --- the grouped rendering itself ----------------------------------------------


def test_each_group_names_its_verb_target_count_and_segments() -> None:
    groups = repeated_walk().evidence().interaction_groups
    lines = "\n".join(render_interaction_groups(groups))

    assert 'click button "Add row"' in lines
    assert "recorded 7 times" in lines
    assert 'fill textbox "Quantity"' in lines
    assert "recorded 2 times" in lines
    assert 'click button "Save"' in lines
    assert "recorded once" in lines


def test_runs_are_stated_when_a_fact_recurs_in_separate_stretches() -> None:
    """Multiplicity and its distribution, so a loop is visible."""
    lines = "\n".join(render_interaction_groups(repeated_walk().evidence().interaction_groups))

    assert "in 2 runs of 4, 3" in lines


def test_one_unbroken_stretch_is_described_as_consecutive() -> None:
    walk = Walk().screen("/", [("button", "Go")]).act("/", "click", "button", "Go", times=5)
    lines = "\n".join(render_interaction_groups(walk.evidence().interaction_groups))

    assert "recorded 5 times consecutively" in lines
    assert "runs of" not in lines


def test_occurrences_that_never_repeat_say_so_rather_than_listing_ones() -> None:
    """`runs of 1, 1, 1, 1` is noise; what it means is "on four occasions"."""
    walk = Walk().screen("/", [("button", "A"), ("button", "B")])
    for _ in range(4):
        walk.act("/", "click", "button", "A").act("/", "click", "button", "B")
    lines = "\n".join(render_interaction_groups(walk.evidence().interaction_groups))

    assert "never consecutively (4 separate occasions)" in lines
    assert "runs of 1, 1" not in lines


def test_every_original_segment_id_appears_in_the_rendering() -> None:
    """The checklist stays closed: nothing is summarised away."""
    evidence = repeated_walk().evidence()
    lines = "\n".join(render_interaction_groups(evidence.interaction_groups))

    for segment_id in evidence.interactions:
        assert segment_id in lines, segment_id


def test_the_rendering_is_deterministic() -> None:
    walk = repeated_walk()
    assert render_interaction_groups(
        walk.evidence().interaction_groups
    ) == render_interaction_groups(walk.evidence().interaction_groups)


# --- stage 1: the observed-screen index ----------------------------------------


def test_the_stage1_index_still_states_the_total_and_the_rule() -> None:
    """The strict wording is kept verbatim; grouping is added beneath it."""
    index = stage1_index(repeated_walk())

    assert "10 interaction(s) recorded on this screen" in index
    assert "every one of which must be cited by an action here:" in index


def test_the_stage1_index_states_how_many_distinct_interactions() -> None:
    index = stage1_index(repeated_walk())

    assert "they are 3 distinct interaction(s)" in index


def test_the_stage1_index_lists_every_segment_grouped() -> None:
    walk = repeated_walk()
    index = stage1_index(walk)

    for segment_id in walk.evidence().interactions:
        assert segment_id in index, segment_id
    assert "cite all of:" in index


def test_the_stage1_prompt_carries_the_grouped_index() -> None:
    walk = repeated_walk()
    evidence = walk.evidence()
    prompt = build_stage1_prompt(
        CONTEXT,
        walk.segments(),
        observed_screens=evidence.screen_requirements(),
        observed_interactions=evidence.interactions_by_screen(),
        observed_controls=evidence.controls_by_screen(),
        observed_groups=evidence.interaction_groups_by_screen(),
    )

    assert "they are 3 distinct interaction(s)" in prompt.user
    assert prompt.prompt_version == STAGE1_PROMPT_VERSION


def test_the_stage1_index_falls_back_to_the_flat_list_without_groups() -> None:
    """Backward compatible: a caller that passes no groups gets what it had."""
    walk = repeated_walk()
    evidence = walk.evidence()
    index = render_observed_screens(
        evidence.screen_requirements(),
        evidence.interactions_by_screen(),
        evidence.controls_by_screen(),
    )

    assert "10 interaction(s) recorded on this screen" in index
    assert "distinct interaction(s)" not in index
    for segment_id in evidence.interactions:
        assert segment_id in index


def test_a_screen_with_no_interactions_gets_no_grouped_section() -> None:
    """A control was observed but nothing was done to it, so there is no fact."""
    walk = Walk().screen("/", [("button", "Go")])
    index = stage1_index(walk)

    assert "1 control(s) recorded on this screen" in index
    assert "interaction(s) recorded on this screen" not in index
    assert "distinct interaction(s)" not in index
    assert "cite all of:" not in index


def test_a_screen_with_neither_says_so() -> None:
    walk = Walk().screen("/")
    index = stage1_index(walk)

    assert "(no controls and no interactions recorded)" in index
    assert "distinct interaction(s)" not in index


# --- stage 1b: the call that returns actions -----------------------------------


def test_stage1b_explains_what_the_segments_record() -> None:
    user = stage1b(repeated_walk())

    assert "WHAT THESE INTERACTIONS ARE (3 distinct)" in user
    assert "Every segment must still be cited" in user


def test_stage1b_permits_several_actions_for_one_group() -> None:
    """Repetition may be the behaviour, so multiplicity must stay expressible."""
    user = stage1b(repeated_walk())

    assert "repetition is itself part of the behaviour" in user
    assert "as many actions as the workflow genuinely needs" in user
    assert "divide that group's segments between them" in user


def test_stage1b_never_suggests_a_segment_may_be_left_out() -> None:
    user = stage1b(repeated_walk())

    assert "never accepted is leaving any segment uncited" in user
    assert "must cite every segment listed under RECORDED INTERACTIONS" in user


def test_stage1b_still_lists_the_segments_themselves() -> None:
    """The grouped section is added beside the catalogue, not instead of it."""
    walk = repeated_walk()
    user = stage1b(walk)

    assert "RECORDED INTERACTIONS (10)" in user
    for segment_id in walk.evidence().interactions:
        assert segment_id in user, segment_id


def test_stage1b_omits_the_section_without_groups() -> None:
    """Backward compatible for any caller that does not supply them."""
    walk = repeated_walk()
    recorded = [s for s in walk.segments() if s.metadata.get("observation_kind") == "action"]
    user = build_screen_actions_prompt(
        CONTEXT,
        screen_id="s1",
        screen_name="A screen",
        elements=[("e1", "Add row")],
        interactions=recorded,
    ).user

    assert "WHAT THESE INTERACTIONS ARE" not in user
    assert "RECORDED INTERACTIONS (10)" in user


def test_stage1b_is_versioned() -> None:
    walk = repeated_walk()
    recorded = [s for s in walk.segments() if s.metadata.get("observation_kind") == "action"]
    prompt = build_screen_actions_prompt(
        CONTEXT,
        screen_id="s1",
        screen_name="A screen",
        elements=[("e1", "Add row")],
        interactions=recorded,
        groups=walk.evidence().interaction_groups,
    )
    assert prompt.prompt_version == STAGE1B_PROMPT_VERSION


# --- ambiguous identities stay separate in the prompt too ----------------------


def test_an_ambiguous_identity_is_presented_one_per_observation() -> None:
    """Two controls sharing a role and a name are never grouped, so the
    checklist must not imply they are one fact."""
    walk = (
        Walk()
        .screen("/", [("button", "Delete"), ("button", "Delete")])
        .act("/", "click", "button", "Delete", times=4)
    )
    index = stage1_index(walk)

    assert "they are 4 distinct interaction(s)" in index
    assert "recorded once" in index
    assert "recorded 4 times" not in index


# --- the guard is unchanged by any of this -------------------------------------


def test_the_prompt_change_does_not_relax_coverage() -> None:
    """The decisive test: presentation moved, validation did not."""
    walk = repeated_walk()
    evidence = walk.evidence()
    add = next(g for g in evidence.interaction_groups if g.target_name == "Add row")

    # Citing one member of a seven-member group leaves six demanded.
    one = [screen("s1", action("a1", add.segment_ids[0]), anchor=add.segment_ids[0])]
    assert len(check_interaction_coverage(one, evidence)) == 9, "6 of the group + 3 others"

    # Citing the whole group leaves only the other facts demanded.
    whole = [screen("s1", action("a1", *add.segment_ids), anchor=add.segment_ids[0])]
    assert len(check_interaction_coverage(whole, evidence)) == 3


def test_repeated_actions_may_be_modelled_separately_and_still_pass() -> None:
    """Seven clicks as seven actions is accepted, exactly as one action is.

    This is what keeps a counter or a row-per-click workflow expressible: the
    engine scores citations, never the number of actions.
    """
    walk = repeated_walk()
    evidence = walk.evidence()
    groups = {g.target_name: g for g in evidence.interaction_groups}
    add = groups["Add row"]

    separately = [
        screen(
            "s1",
            *[action(f"add-{i}", segment_id) for i, segment_id in enumerate(add.segment_ids)],
            action("save", *groups["Save"].segment_ids),
            action("qty", *groups["Quantity"].segment_ids),
            anchor=add.segment_ids[0],
        )
    ]
    assert check_interaction_coverage(separately, evidence) == []
    assert len(separately[0].actions) == 9, "seven separate clicks plus two others"

    merged = [
        screen(
            "s1",
            action("add", *add.segment_ids),
            action("save", *groups["Save"].segment_ids),
            action("qty", *groups["Quantity"].segment_ids),
            anchor=add.segment_ids[0],
        )
    ]
    assert check_interaction_coverage(merged, evidence) == []
    assert len(merged[0].actions) == 3, "and the merged shape is equally valid"


def test_dropping_one_reference_from_either_shape_fails() -> None:
    walk = repeated_walk()
    evidence = walk.evidence()
    add = next(g for g in evidence.interaction_groups if g.target_name == "Add row")
    others = [s for s in interaction_ids(evidence, "home") if s not in add.segment_ids]

    short = [
        screen(
            "s1",
            action("add", *add.segment_ids[:-1]),
            action("rest", *others),
            anchor=add.segment_ids[0],
        )
    ]
    problems = check_interaction_coverage(short, evidence)
    assert len(problems) == 1
    assert problems[0].segment_ids == (add.segment_ids[-1],)


def test_the_problem_detail_also_names_the_group() -> None:
    """A repair is told the same thing the request was."""
    walk = repeated_walk()
    evidence = walk.evidence()
    problems = check_interaction_coverage([], evidence)
    details = " ".join(p.detail for p in problems)

    assert "7 recordings of the same fact" in details
    assert 'click button "Add row"' in details


# --- generic wording -----------------------------------------------------------


@pytest.mark.parametrize(
    "forbidden",
    ["saucedemo", "saucelabs", "herokuapp", "demoblaze", "the-internet", "shopsphere"],
)
def test_the_rendering_names_no_application(forbidden: str) -> None:
    text = (stage1_index(repeated_walk()) + stage1b(repeated_walk())).lower()
    assert forbidden not in text


def test_the_rendering_uses_only_recorded_vocabulary() -> None:
    """Verb, role, name and counts - nothing invented, nothing domain-specific."""
    walk = (
        Walk()
        .screen("/", [("switch", "Dark mode")])
        .act("/", "check", "switch", "Dark mode", times=2)
    )
    lines = "\n".join(render_interaction_groups(walk.evidence().interaction_groups))

    assert 'check switch "Dark mode"' in lines, "the recording's own words"
