"""Source-completeness validation tests (M3).

The regression suite for a real failure: a Gemini run over a 14-segment
walkthrough capture returned two screens, zero elements, zero actions and two
null-triggered navigation edges, and every existing signal read clean —
`traceability.ok` true, `claim_coverage` 1.0.

Coverage is asserted **per observation**: every recorded interaction cited by an
action, every recorded control represented by its own element, every recorded
movement cited by an edge that names the interaction the recorder says caused
it. The tests are equally concerned with what must still pass — merging,
automatic redirects, prose sources — since an over-strict guard would only move
the defect into a repair loop.

Pure module, so no provider, no database and no key anywhere in this file. The
end-to-end half lives in `tests/test_flow_staged.py`.
"""

from typing import Any

import pytest

from app.core.errors import CompletenessError
from app.flow.completeness import (
    ACTION_KIND,
    CONTROL_COUNT,
    CONTROLS,
    NAVIGATION_KIND,
    OBSERVATION_INDEX,
    OBSERVATION_KIND,
    SCREEN_KEY,
    SCREEN_KIND,
    TARGET_NAME,
    TARGET_ROLE,
    TRIGGER_INDEX,
    CompletenessKind,
    CompletenessReport,
    ControlIdentity,
    SourceEvidence,
    check_completeness,
    element_citation_sets,
    validate_completeness,
)
from app.flow.staged import FlowDraft, NavigationPlan, assemble_flow
from app.flow.traceability import Origin, check_traceability
from app.schemas.enums import SourceConfidence
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from tests.completeness_fixtures import (
    DASHBOARD_KEY,
    LOGIN_KEY,
    PATH_KEY,
    complete_draft_data,
    complete_navigation_data,
    covering_responses,
    draft_dropping_control,
    draft_dropping_interaction,
    merged_draft_data,
    merged_navigation_data,
    navigation_dropping_edge,
    navigation_naming_the_wrong_action,
    navigation_with_an_invented_edge,
    normalized_name_draft_data,
    observed_failure_draft_data,
    observed_failure_navigation_data,
    path_keyed_segments,
    real_counterexample,
    redirect_segments,
    ref,
    repeated_navigation_data,
    repeated_navigation_segments,
    segment_id,
    walkthrough_segments,
)
from tests.flow_fixtures import canonical_flow, ingested_segments
from tests.flow_fixtures import segment_id as prose_segment_id


def evidence(segments: list[SourceSegment] | None = None) -> SourceEvidence:
    return SourceEvidence.from_segments(
        segments if segments is not None else walkthrough_segments()
    )


def draft(data: dict[str, Any] | None = None) -> FlowDraft:
    return FlowDraft.model_validate(data if data is not None else complete_draft_data())


def flow(draft_data: dict[str, Any], navigation_data: dict[str, Any]) -> Flow:
    return assemble_flow(
        FlowDraft.model_validate(draft_data), NavigationPlan.model_validate(navigation_data)
    )


def report(
    draft_data: dict[str, Any] | None = None,
    navigation_data: dict[str, Any] | None = None,
    segments: list[SourceSegment] | None = None,
) -> CompletenessReport:
    """The verdict on one assembled flow, against one capture's evidence."""
    assembled = flow(
        draft_data if draft_data is not None else complete_draft_data(),
        navigation_data if navigation_data is not None else complete_navigation_data(),
    )
    return check_completeness(
        assembled.screens, evidence(segments), navigation=assembled.navigation
    )


# --- 1. the evidence, read off canonical ingestion metadata --------------------


def test_the_capture_yields_one_segment_per_observation() -> None:
    assert len(walkthrough_segments()) == 14


def test_every_recorded_interaction_is_an_evidence_unit() -> None:
    """Nine interactions, each individually accountable."""
    found = evidence().interactions
    assert len(found) == 9
    assert found[segment_id(9)] == DASHBOARD_KEY
    assert set(found.values()) == {LOGIN_KEY, DASHBOARD_KEY}


def test_controls_are_identified_by_role_and_name_within_their_screen() -> None:
    assert set(evidence().controls) == {
        ControlIdentity(LOGIN_KEY, "textbox", "Email"),
        ControlIdentity(LOGIN_KEY, "textbox", "Password"),
        ControlIdentity(LOGIN_KEY, "button", "Log in"),
        ControlIdentity(DASHBOARD_KEY, "button", "Log out"),
    }


def test_a_controls_evidence_spans_every_observation_of_it() -> None:
    """Both screen visits that listed it, and every interaction that hit it."""
    found = evidence().controls[ControlIdentity(LOGIN_KEY, "textbox", "Email")]
    assert found == {segment_id(0), segment_id(1), segment_id(2), segment_id(11)}


def test_an_interaction_target_no_screen_listed_is_not_a_control() -> None:
    """The submit interactions target a form, which no screen lists as a control.

    Demanding an element for it would be inventing a control the source never
    declared, so a screen's own control list stays the authority.
    """
    assert not [identity for identity in evidence().controls if identity.role == "form"]


def test_navigation_triggers_resolve_to_the_triggering_segment() -> None:
    """`trigger_index` is an observation index; the guard needs the segment."""
    assert evidence().navigations == {
        segment_id(7): segment_id(6),
        segment_id(10): segment_id(9),
    }


def test_an_untriggered_navigation_resolves_to_none() -> None:
    assert evidence(redirect_segments()).navigations == {segment_id(3): None}


def test_prose_segments_carry_no_evidence() -> None:
    """A specification cannot be mined without a keyword heuristic, so it is not."""
    assert evidence(ingested_segments()).is_empty is True


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {OBSERVATION_KIND: "something_else", SCREEN_KEY: "x"},
        {OBSERVATION_KIND: ACTION_KIND},
        {OBSERVATION_KIND: ACTION_KIND, SCREEN_KEY: ""},
        {OBSERVATION_KIND: SCREEN_KIND, SCREEN_KEY: "x", CONTROL_COUNT: "three"},
        {OBSERVATION_KIND: SCREEN_KIND, SCREEN_KEY: "x", CONTROL_COUNT: True},
        {OBSERVATION_KIND: SCREEN_KIND, SCREEN_KEY: "x", CONTROLS: "not a list"},
        {OBSERVATION_KIND: NAVIGATION_KIND, SCREEN_KEY: "x"},
    ],
)
def test_unrecognised_metadata_makes_no_demand(metadata: dict[str, Any]) -> None:
    """Evidence is an observation about the source, never an assumption."""
    segments = ingested_segments()
    segments[0].metadata.update(metadata)
    found = evidence(segments)

    assert not found.interactions
    assert not found.controls
    assert not found.control_counts


def test_a_navigation_with_an_unresolvable_trigger_demands_no_action() -> None:
    """A dangling index cannot be checked, so it is treated as untriggered."""
    segments = walkthrough_segments()
    for segment in segments:
        if segment.metadata.get(OBSERVATION_KIND) == NAVIGATION_KIND:
            segment.metadata[TRIGGER_INDEX] = 999
    assert evidence(segments).triggered_navigations() == {}


def test_the_metadata_keys_match_what_ingestion_actually_writes() -> None:
    """Drift guard: the keys are mirrored, not imported, so pin them.

    `app.flow.completeness` must not depend on an ingestion package — the same
    rule `app.flow.traceability` follows with the ORM enums — so the constants
    are duplicated and this test is what keeps them honest.
    """
    from app.ingestion.walkthrough import observation_metadata
    from tests.walkthrough_fixtures import capture

    written = [observation_metadata(o) for o in capture().observations]
    by_kind = {entry[OBSERVATION_KIND]: entry for entry in written}
    assert set(by_kind) == {SCREEN_KIND, ACTION_KIND, NAVIGATION_KIND}

    assert {OBSERVATION_INDEX, SCREEN_KEY, CONTROLS, CONTROL_COUNT} <= set(by_kind[SCREEN_KIND])
    assert {TARGET_ROLE, TARGET_NAME} <= set(by_kind[ACTION_KIND])
    assert TRIGGER_INDEX in by_kind[NAVIGATION_KIND]

    control = by_kind[SCREEN_KIND][CONTROLS][0]
    assert set(control) == {"role", "name"}, "identity only, never a value"


# --- 2. the observed failure ----------------------------------------------------


def test_the_observed_failure_is_rejected() -> None:
    """Screens populated, elements and actions empty: the exact real output."""
    verdict = report(observed_failure_draft_data(), observed_failure_navigation_data())

    assert verdict.ok is False
    assert verdict.problem_kinds() == {
        "unrepresented_action": 9,
        "unrepresented_control": 4,
        # `unresolved_causality`, not `untriggered_navigation`: this draft
        # declares no actions at all, so the interaction the recorder blames
        # for each movement is cited by nothing and there is no right action to
        # name yet. The two are separated because they are repaired
        # differently - declare the action, versus name the one that exists.
        "unresolved_causality": 2,
    }


def test_the_observed_failure_passes_traceability_untouched() -> None:
    """Proves the guard is additive: the old contract still says this is fine.

    If this ever fails, traceability has been changed to compensate, which is
    not what fixed the bug.
    """
    rejected = draft(observed_failure_draft_data()).to_flow()
    allowed = {segment.segment_id for segment in walkthrough_segments()}
    traced = check_traceability(rejected, allowed, origin=Origin.AI_GENERATED)

    assert traced.ok is True
    assert traced.coverage.claim_coverage == 1.0


def test_a_faithful_reconstruction_is_accepted() -> None:
    assert report().ok is True


def test_a_derived_covering_answer_is_accepted_for_any_capture() -> None:
    """One claim per observation, built from metadata alone."""
    for segments in (walkthrough_segments(), redirect_segments()):
        draft_data, navigation_data = covering_responses(segments)
        assert report(draft_data, navigation_data, segments).ok is True


# --- 3. interactions: every one, or it is a drop --------------------------------


def action_problems(verdict: CompletenessReport) -> list[Any]:
    return [
        problem
        for problem in verdict.problems
        if problem.kind is CompletenessKind.UNREPRESENTED_ACTION
    ]


@pytest.mark.parametrize("ordinal", [1, 2, 3, 4, 5, 6, 9, 12, 13])
def test_dropping_any_one_recorded_interaction_fails(ordinal: int) -> None:
    """Every interaction in the capture is individually accountable.

    Dropping one of the two trigger interactions (6 and 9) breaks the trigger
    rule as well, which is correct, so the interaction problem is asserted to be
    present rather than to be the only one.
    """
    verdict = report(draft_dropping_interaction(ordinal))

    assert verdict.ok is False
    assert [problem.segment_ids for problem in action_problems(verdict)] == [(segment_id(ordinal),)]


def test_dropping_a_non_trigger_interaction_fails_on_that_alone() -> None:
    """Nothing else is disturbed when the interaction caused no movement."""
    verdict = report(draft_dropping_interaction(2))

    assert verdict.problem_kinds() == {"unrepresented_action": 1}
    assert verdict.problems[0].segment_ids == (segment_id(2),)


def test_the_problem_names_the_screen_the_interaction_happened_on() -> None:
    problem = action_problems(report(draft_dropping_interaction(9)))[0]
    assert problem.screen_key == DASHBOARD_KEY
    assert problem.path == "screens[].actions"


def test_merging_interactions_into_one_action_passes_when_refs_are_kept() -> None:
    """Two actions for nine interactions, every reference retained."""
    merged = draft(merged_draft_data())
    assert sum(len(screen.actions) for screen in merged.screens) == 2

    assert report(merged_draft_data(), merged_navigation_data()).ok is True


def test_a_merged_action_that_loses_one_ref_still_fails() -> None:
    """The difference between merging and dropping is the surviving refs."""
    data = merged_draft_data()
    action = data["screens"][0]["actions"][0]
    action["source_refs"] = [
        item for item in action["source_refs"] if item["segment_id"] != segment_id(3)
    ]
    verdict = report(data, merged_navigation_data())

    assert verdict.ok is False
    assert verdict.problems[0].segment_ids == (segment_id(3),)


# --- 4. controls: each one needs its own element ---------------------------------


@pytest.mark.parametrize("label", ["Email", "Password", "Log in", "Log out"])
def test_dropping_any_one_observed_control_fails(label: str) -> None:
    verdict = report(draft_dropping_control(label))

    assert verdict.ok is False
    assert [problem.kind for problem in verdict.problems] == [
        CompletenessKind.UNREPRESENTED_CONTROL
    ]


def test_one_element_cannot_represent_two_controls() -> None:
    """The reason coverage is a matching, not an intersection.

    A screen observation evidences every control it listed, so a single element
    citing that segment would otherwise satisfy all three of them.
    """
    data = complete_draft_data()
    data["screens"][0]["elements"] = [
        {
            "element_id": "sole",
            "label": "Sign-in form",
            "element_type": "form",
            "source_refs": [ref(0)],
        }
    ]
    for action in data["screens"][0]["actions"]:
        action["element_id"] = None
    verdict = report(data)

    assert verdict.ok is False
    assert verdict.problem_kinds() == {"unrepresented_control": 2}, "one of three matched"


def test_an_element_may_cite_an_interaction_instead_of_the_screen() -> None:
    """ "The user fills in the Email textbox" names the control just as well."""
    data = complete_draft_data()
    data["screens"][0]["elements"][0]["source_refs"] = [ref(1)]
    assert report(data).ok is True


def test_one_element_may_represent_a_control_observed_repeatedly() -> None:
    """The login screen is observed twice; its controls are still three."""
    found = evidence().controls[ControlIdentity(LOGIN_KEY, "button", "Log in")]
    assert {segment_id(0), segment_id(11)} <= found
    assert report().ok is True


def test_an_elements_validations_count_as_citations() -> None:
    data = complete_draft_data()
    element = data["screens"][0]["elements"][0]
    element["validations"] = [{"description": "Must be an email", "source_refs": [ref(0)]}]
    element["source_refs"] = []

    citations = element_citation_sets(draft(data).screens)
    assert any(segment_id(0) in entry for entry in citations)
    assert report(data).ok is True


def test_a_screen_observed_without_controls_demands_no_element() -> None:
    segments = walkthrough_segments()
    for segment in segments:
        if segment.metadata.get(OBSERVATION_KIND) == SCREEN_KIND:
            segment.metadata[CONTROLS] = []
    assert not evidence(segments).controls


# --- 4b. a recorded interaction is cited explicitly -----------------------------
#
# From a real run: eight of nine interaction citations were `explicit`, and the
# ninth was `inferred`, explaining a screen-name normalisation
# ("the interaction log refers to the 'Dashboard' screen as 'dashboard.html'").
# The interaction itself was recorded outright, so `inferred` misdescribed it.
# Traceability could not catch this: it checks only that an `inferred` ref
# carries a reason, and cannot know a segment is machine-recorded.


def path_keyed_evidence() -> SourceEvidence:
    return evidence(path_keyed_segments())


def path_keyed_report(confidence: str) -> CompletenessReport:
    assembled = flow(
        normalized_name_draft_data(interaction_confidence=confidence),
        complete_navigation_data(),
    )
    return check_completeness(
        assembled.screens, path_keyed_evidence(), navigation=assembled.navigation
    )


def test_the_capture_keys_a_screen_differently_from_its_readable_name() -> None:
    """The fixture's premise: the two genuinely differ, as a URL key does."""
    assert PATH_KEY != DASHBOARD_KEY
    assert PATH_KEY in set(path_keyed_evidence().interactions.values())


def test_an_explicit_interaction_citation_is_accepted_despite_a_renamed_screen() -> None:
    """The required outcome: renaming the screen costs the action nothing."""
    assert path_keyed_report("explicit").ok is True


def test_an_action_citing_a_recorded_interaction_as_inferred_is_rejected() -> None:
    verdict = path_keyed_report("inferred")

    assert verdict.ok is False
    assert [problem.kind for problem in verdict.problems] == [
        CompletenessKind.DOWNGRADED_INTERACTION
    ]


def test_the_accepted_action_cites_explicitly_with_no_inference_reason() -> None:
    """`SourceRef` forbids a reason on an explicit ref, so one implies the other."""
    assembled = flow(normalized_name_draft_data(), complete_navigation_data())
    reference = assembled.screens[1].actions[0].source_refs[0]

    assert reference.segment_id == segment_id(9)
    assert reference.confidence is SourceConfidence.EXPLICIT
    assert reference.inference_reason is None


def test_screen_identity_normalization_may_still_be_inferred() -> None:
    """The scope of the rule: only an action's own citation is constrained.

    The screen claim keeps the `inferred` citation with its reason — reconciling
    a path-derived key with a readable name is a real inference — and the flow is
    still accepted.
    """
    assembled = flow(normalized_name_draft_data(), complete_navigation_data())
    screen = assembled.screens[1]
    normalization = screen.source_refs[1]

    assert screen.name == "Dashboard"
    assert normalization.confidence is SourceConfidence.INFERRED
    assert normalization.inference_reason is not None
    assert path_keyed_report("explicit").ok is True


def test_the_problem_names_the_exact_reference() -> None:
    """A repair prompt needs the path, the segment and the action."""
    problem = path_keyed_report("inferred").problems[0]

    assert problem.path == "screens[1].actions[0].source_refs[0]"
    assert problem.segment_ids == (segment_id(9),)
    assert problem.screen_key == PATH_KEY
    assert "must cite it with confidence" in problem.detail


def test_an_element_may_still_infer_from_an_interaction() -> None:
    """Not tightened: an element derived from an interaction is a real inference."""
    data = normalized_name_draft_data()
    data["screens"][1]["elements"][0]["source_refs"] = [
        {
            "segment_id": segment_id(9),
            "confidence": "inferred",
            "inference_reason": "The interaction names the control it targeted.",
        }
    ]
    assembled = flow(data, complete_navigation_data())

    assert check_completeness(
        assembled.screens, path_keyed_evidence(), navigation=assembled.navigation
    ).ok


def test_a_merged_action_must_cite_every_interaction_explicitly() -> None:
    """One downgraded ref among several is still a downgrade."""
    data = merged_draft_data()
    action = data["screens"][0]["actions"][0]
    action["source_refs"] = [
        item for item in action["source_refs"] if item["segment_id"] != segment_id(4)
    ] + [
        {
            "segment_id": segment_id(4),
            "confidence": "inferred",
            "inference_reason": "Derived from the surrounding interactions.",
        }
    ]
    verdict = report(data, merged_navigation_data())

    assert verdict.problem_kinds() == {"downgraded_interaction": 1}
    assert verdict.problems[0].segment_ids == (segment_id(4),)


def test_a_prose_flow_may_infer_freely() -> None:
    """No recorded interactions, so the rule makes no demand at all."""
    canonical = canonical_flow()
    inferred = [
        reference
        for screen in canonical.screens
        for action in screen.actions
        for reference in action.source_refs
        if reference.confidence is SourceConfidence.INFERRED
    ]
    assert check_completeness(
        canonical.screens, evidence(ingested_segments()), navigation=canonical.navigation
    ).ok, f"prose inference must stay legal ({len(inferred)} inferred action refs)"


def test_confidence_is_not_checked_on_elements_or_navigation() -> None:
    """Only `check_interaction_confidence` constrains confidence, and only actions."""
    data = normalized_name_draft_data()
    navigation = complete_navigation_data()
    navigation["navigation"][1]["source_refs"] = [
        {
            "segment_id": segment_id(10),
            "confidence": "inferred",
            "inference_reason": "The movement follows from the log out.",
        }
    ]
    assembled = flow(data, navigation)

    assert check_completeness(
        assembled.screens, path_keyed_evidence(), navigation=assembled.navigation
    ).ok


# --- 5. the pre-`controls` fallback ---------------------------------------------
#
# Segments ingested before screen metadata named its controls carry only a
# count. The guard must still work on them: a project does not get re-ingested
# because the validator improved.


def counted_only(segments: list[SourceSegment]) -> list[SourceSegment]:
    """The same segments as an older ingestion would have written them."""
    for segment in segments:
        segment.metadata.pop(CONTROLS, None)
    return segments


def test_the_count_fallback_activates_without_control_identities() -> None:
    found = evidence(counted_only(walkthrough_segments()))
    assert not found.controls
    assert found.control_counts[LOGIN_KEY][0] == 3
    assert found.control_counts[DASHBOARD_KEY][0] == 1


def test_the_count_fallback_accepts_enough_elements() -> None:
    assert report(segments=counted_only(walkthrough_segments())).ok is True


def test_the_count_fallback_rejects_too_few_elements() -> None:
    verdict = report(
        draft_dropping_control("Password"), segments=counted_only(walkthrough_segments())
    )
    assert verdict.ok is False
    assert verdict.problem_kinds() == {"underrepresented_screen": 1}


def test_the_count_fallback_still_checks_interactions_and_navigation() -> None:
    """Only control identity degrades; nothing else does."""
    verdict = report(
        draft_dropping_interaction(4),
        navigation_dropping_edge(0),
        counted_only(walkthrough_segments()),
    )
    assert verdict.problem_kinds() == {
        "unrepresented_action": 1,
        "unrepresented_navigation": 1,
    }


# --- 6. navigation: every movement, with the right cause ------------------------


@pytest.mark.parametrize("index", [0, 1])
def test_dropping_any_one_recorded_navigation_fails(index: int) -> None:
    verdict = report(navigation_data=navigation_dropping_edge(index))

    assert verdict.ok is False
    assert [problem.kind for problem in verdict.problems] == [
        CompletenessKind.UNREPRESENTED_NAVIGATION
    ]
    assert verdict.problems[0].path == "navigation"


def test_an_edge_naming_an_action_that_does_not_cite_the_trigger_fails() -> None:
    """The reference resolves and `Flow` accepts it; only the recorder knows."""
    verdict = report(navigation_data=navigation_naming_the_wrong_action())

    assert verdict.ok is False
    assert [problem.kind for problem in verdict.problems] == [
        CompletenessKind.UNTRIGGERED_NAVIGATION
    ]
    problem = verdict.problems[0]
    assert problem.segment_ids == (segment_id(6), segment_id(7))
    assert "enter-email" in problem.detail


def test_a_null_action_id_fails_when_the_movement_had_a_trigger() -> None:
    verdict = report(navigation_data=observed_failure_navigation_data())

    assert verdict.problem_kinds() == {"untriggered_navigation": 2}
    assert "`action_id` is null" in verdict.problems[0].detail


def test_a_merged_action_satisfies_the_trigger_it_absorbed() -> None:
    """`sign-in` covers eight interactions including the recorded trigger."""
    assert report(merged_draft_data(), merged_navigation_data()).ok is True


def test_an_automatic_navigation_may_still_be_null() -> None:
    """Requirement, not an oversight: a redirect has no interaction to name."""
    segments = redirect_segments()
    draft_data, navigation_data = covering_responses(segments)

    assert navigation_data["navigation"][0]["action_id"] is None
    assert report(draft_data, navigation_data, segments).ok is True


def test_an_automatic_navigation_may_also_name_an_action() -> None:
    """Null is permitted there, not required — the guard makes no demand."""
    segments = redirect_segments()
    draft_data, navigation_data = covering_responses(segments)
    navigation_data["navigation"][0]["action_id"] = draft_data["screens"][0]["actions"][0][
        "action_id"
    ]

    assert report(draft_data, navigation_data, segments).ok is True


def test_navigation_is_not_checked_on_a_stage_one_draft() -> None:
    """Stage 1 owns no navigation, so it cannot be judged on edges."""
    verdict = check_completeness(draft().screens, evidence(), include_navigation=False)

    assert verdict.ok is True
    assert verdict.navigation_count == 2
    assert verdict.triggered_navigation_count == 2


def test_a_draft_judged_with_navigation_included_reports_the_missing_edges() -> None:
    """The flag is what makes stage 1 safe, so prove it matters."""
    verdict = check_completeness(draft().screens, evidence(), include_navigation=True)
    assert verdict.problem_kinds() == {"unrepresented_navigation": 2}


# --- 6b. navigation is a one-to-one correspondence ------------------------------
#
# From a real run: two recorded movements, three generated edges. Edges 0 and 1
# both cited navigation observation 7, and edge 0 named an action that was not
# the recorder's trigger for it. Coverage accepted this because the rule asked
# whether *some* citing edge named the trigger — so the correct edge excused the
# wrong one.


def counterexample_report() -> CompletenessReport:
    draft_data, navigation_data = real_counterexample()
    return report(draft_data, navigation_data)


def test_the_real_counterexample_is_rejected() -> None:
    """Three edges for two movements, with one wrong trigger."""
    verdict = counterexample_report()

    assert verdict.ok is False
    assert verdict.problem_kinds() == {
        "duplicated_navigation": 1,
        "untriggered_navigation": 1,
    }


def test_the_duplicate_names_the_movement_and_the_edges() -> None:
    problem = next(
        p
        for p in counterexample_report().problems
        if p.kind is CompletenessKind.DUPLICATED_NAVIGATION
    )
    assert problem.segment_ids == (segment_id(7),)
    assert "represented by 2 edges" in problem.detail
    assert "[0, 1]" in problem.detail


def test_the_wrong_trigger_is_blamed_on_the_offending_edge_alone() -> None:
    """Per edge, not across them: edge 0 is named, edge 1 is not."""
    problem = next(
        p
        for p in counterexample_report().problems
        if p.kind is CompletenessKind.UNTRIGGERED_NAVIGATION
    )
    assert problem.path == "navigation[0]"
    assert problem.segment_ids == (segment_id(6), segment_id(7))
    assert "'click-log-in'" in problem.detail
    assert "does not cite it" in problem.detail


def test_a_correct_edge_no_longer_excuses_a_wrong_one() -> None:
    """The precise regression: the old `any()` accepted this pair."""
    draft_data, navigation_data = real_counterexample()
    assembled = flow(draft_data, navigation_data)
    citing = [
        index
        for index, edge in enumerate(assembled.navigation)
        if segment_id(7) in {reference.segment_id for reference in edge.source_refs}
    ]
    assert citing == [0, 1], "both edges claim the same movement"

    # Edge 1 is correct on its own terms; edge 0 must still be reported.
    trigger_problems = [
        problem.path
        for problem in counterexample_report().problems
        if problem.kind is CompletenessKind.UNTRIGGERED_NAVIGATION
    ]
    assert trigger_problems == ["navigation[0]"]


# a. one observation -> exactly one covering edge


def test_one_recorded_movement_is_represented_by_exactly_one_edge() -> None:
    assert report().ok is True
    assert len(evidence().navigations) == 2


def test_two_edges_for_one_movement_are_rejected() -> None:
    """Even when both name the correct trigger."""
    data = complete_navigation_data()
    data["navigation"].append(dict(data["navigation"][0]))
    verdict = report(navigation_data=data)

    assert verdict.problem_kinds() == {"duplicated_navigation": 1}
    assert verdict.problems[0].segment_ids == (segment_id(7),)


# b/c. the trigger must resolve to the action that cites it


def test_the_trigger_resolves_through_the_action_that_cites_it() -> None:
    """Segment 7's trigger is segment 6, and `submit-login` cites segment 6."""
    assert evidence().navigations[segment_id(7)] == segment_id(6)

    assembled = flow(complete_draft_data(), complete_navigation_data())
    edge = assembled.navigation[0]
    action = next(
        action
        for screen in assembled.screens
        for action in screen.actions
        if action.action_id == edge.action_id
    )
    assert segment_id(6) in {reference.segment_id for reference in action.source_refs}
    assert report().ok is True


def test_an_action_that_does_not_cite_the_trigger_is_rejected() -> None:
    verdict = report(navigation_data=navigation_naming_the_wrong_action())

    assert verdict.problem_kinds() == {"untriggered_navigation": 1}
    assert verdict.problems[0].path == "navigation[0]"


# e. an edge must be grounded in a recorded movement


def test_an_invented_edge_with_no_navigation_evidence_is_rejected() -> None:
    """Cites an interaction, which records what the user did, not a transition."""
    verdict = report(navigation_data=navigation_with_an_invented_edge())

    assert verdict.problem_kinds() == {"ungrounded_navigation": 1}
    problem = verdict.problems[0]
    assert problem.path == "navigation[2]"
    assert problem.segment_ids == (segment_id(6),)
    assert "none of them records a movement" in problem.detail


def test_an_edge_citing_only_prose_is_left_alone() -> None:
    """A mixed project may ground an edge in a written specification."""
    mixed = [*ingested_segments(), *walkthrough_segments()]
    data = complete_navigation_data()
    data["navigation"].append(
        {
            "from_screen_id": "login",
            "to_screen_id": "dashboard",
            "action_id": None,
            "source_refs": [{"segment_id": prose_segment_id(6), "confidence": "explicit"}],
        }
    )
    assert report(navigation_data=data, segments=mixed).ok is True


# f. genuinely repeated navigation keeps its own edge


def test_two_recorded_movements_between_the_same_screens_may_have_two_edges() -> None:
    """Identity is the evidence, never `from`/`to`/`action_id`."""
    segments = repeated_navigation_segments()
    assembled = flow(complete_draft_data(), repeated_navigation_data())

    shapes = [
        (edge.from_screen_id, edge.to_screen_id, edge.action_id) for edge in assembled.navigation
    ]
    assert shapes[0] == shapes[2], "identical in shape"
    assert len(evidence(segments).navigations) == 3
    assert report(complete_draft_data(), repeated_navigation_data(), segments).ok is True


def test_one_of_two_repeated_movements_left_out_still_fails() -> None:
    segments = repeated_navigation_segments()
    verdict = report(complete_draft_data(), complete_navigation_data(), segments)

    assert verdict.problem_kinds() == {"unrepresented_navigation": 1}
    assert verdict.problems[0].segment_ids == (segment_id(14),)


# g. automatic navigation may still be null


def test_an_automatic_movement_may_still_be_null_and_needs_no_action() -> None:
    segments = redirect_segments()
    draft_data, navigation_data = covering_responses(segments)

    assert navigation_data["navigation"][0]["action_id"] is None
    assert report(draft_data, navigation_data, segments).ok is True


# h/i. the current walkthrough flow passes, and traceability is untouched


def test_the_current_walkthrough_flow_passes_every_navigation_rule() -> None:
    verdict = report()
    assert verdict.ok is True
    assert verdict.navigation_count == 2
    assert verdict.triggered_navigation_count == 2


def test_traceability_is_unaffected_by_the_navigation_rules() -> None:
    """The counterexample is traceability-clean, so the guard added the verdict."""
    draft_data, navigation_data = real_counterexample()
    assembled = flow(draft_data, navigation_data)
    allowed = {segment.segment_id for segment in walkthrough_segments()}

    traced = check_traceability(assembled, allowed, origin=Origin.AI_GENERATED)
    assert traced.ok is True
    assert not traced.problems
    assert traced.coverage.claim_coverage == 1.0


# --- 7. prose and non-walkthrough flows are unaffected --------------------------


def test_a_prose_sourced_flow_with_no_actions_is_still_accepted() -> None:
    """Requirement, not an accident: some flows legitimately have no actions."""
    data = canonical_flow().model_dump()
    for screen in data["screens"]:
        screen["actions"] = []
        screen["elements"] = []
    for edge in data["navigation"]:
        edge["action_id"] = None
    stripped = Flow.model_validate(data)

    assert check_completeness(
        stripped.screens, evidence(ingested_segments()), navigation=stripped.navigation
    ).ok


def test_the_canonical_flow_passes_against_prose_evidence() -> None:
    canonical = canonical_flow()
    assert check_completeness(
        canonical.screens, evidence(ingested_segments()), navigation=canonical.navigation
    ).ok


def test_an_empty_segment_list_makes_no_demand() -> None:
    assert check_completeness(draft().screens, SourceEvidence.from_segments([])).ok


def test_a_mixed_project_only_demands_what_was_recorded() -> None:
    """Prose and a capture in one project: the prose adds no requirements."""
    mixed = [*ingested_segments(), *walkthrough_segments()]

    assert len(evidence(mixed).interactions) == 9
    assert report(segments=mixed).ok is True


# --- 8. the raising entry point and its error -----------------------------------


def test_validate_returns_the_report_when_complete() -> None:
    assembled = flow(complete_draft_data(), complete_navigation_data())
    verdict = validate_completeness(assembled.screens, evidence(), navigation=assembled.navigation)

    assert verdict.ok is True
    assert verdict.interaction_count == 9
    assert verdict.control_count == 4
    assert verdict.navigation_count == 2


def test_validate_raises_completeness_error_when_evidence_is_dropped() -> None:
    assembled = flow(observed_failure_draft_data(), observed_failure_navigation_data())
    with pytest.raises(CompletenessError) as exc:
        validate_completeness(assembled.screens, evidence(), navigation=assembled.navigation)

    details = exc.value.details
    assert details["problem_count"] == 15
    assert details["interaction_count"] == 9
    assert details["observed_control_count"] == 4
    assert details["triggered_navigation_count"] == 2


def test_the_error_labels_the_stage_that_produced_it() -> None:
    with pytest.raises(CompletenessError) as exc:
        validate_completeness(
            draft(observed_failure_draft_data()).screens,
            evidence(),
            include_navigation=False,
            stage="stage1",
        )
    assert exc.value.details["stage"] == "stage1"


def test_the_error_serializes_for_stored_diagnostics() -> None:
    with pytest.raises(CompletenessError) as exc:
        validate_completeness(
            draft(observed_failure_draft_data()).screens, evidence(), include_navigation=False
        )

    payload = exc.value.to_dict()
    assert payload["code"] == "completeness_error"
    assert payload["type"] == "CompletenessError"
    assert all(
        {"path", "kind", "detail"} <= set(problem) for problem in payload["details"]["problems"]
    )


def test_the_error_carries_no_segment_text() -> None:
    """Details reach `processing_runs.error_details`; source text must not."""
    texts = [segment.text for segment in walkthrough_segments()]
    with pytest.raises(CompletenessError) as exc:
        validate_completeness(
            draft(observed_failure_draft_data()).screens, evidence(), include_navigation=False
        )

    rendered = repr(exc.value.to_dict())
    assert not [text for text in texts if text in rendered]


def test_problem_details_are_limited() -> None:
    verdict = report(observed_failure_draft_data(), observed_failure_navigation_data())

    assert len(verdict.to_details(limit=2)["problems"]) == 2
    assert verdict.to_details(limit=2)["problem_count"] == 15


def test_problems_are_deterministic() -> None:
    """The matching walks sorted candidates, so repair prompts never churn."""
    first = report(observed_failure_draft_data(), observed_failure_navigation_data())
    second = report(observed_failure_draft_data(), observed_failure_navigation_data())

    assert [problem.to_dict() for problem in first.problems] == [
        problem.to_dict() for problem in second.problems
    ]


# --- 9. the module stays pure ---------------------------------------------------


def test_completeness_imports_no_database_or_vendor_sdk() -> None:
    """Imports only: the docstring names the ingestion module it mirrors."""
    import pathlib

    import app.flow.completeness as module

    source = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    imports = [
        line for line in source.splitlines() if line.lstrip().startswith(("import ", "from "))
    ]
    for forbidden in ("sqlalchemy", "fastapi", "app.models", "app.ingestion", "genai"):
        assert not [line for line in imports if forbidden in line], forbidden


def test_the_guard_never_mutates_the_flow() -> None:
    """It rejects; it does not repair. Nothing is added to fill a gap."""
    assembled = flow(observed_failure_draft_data(), observed_failure_navigation_data())
    before = assembled.model_dump()

    check_completeness(assembled.screens, evidence(), navigation=assembled.navigation)
    assert assembled.model_dump() == before
