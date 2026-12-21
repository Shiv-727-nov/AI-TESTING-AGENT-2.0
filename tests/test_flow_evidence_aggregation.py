"""Aggregating repeated interaction evidence (F1).

`check_interaction_coverage` requires a citation for every recorded interaction
segment. That is right when every observation is a distinct fact, and wrong when
a walkthrough records the same fact many times: a real 219-observation capture
held 140 interaction observations for 45 distinct interactions — 18 of them the
same textbox and 12 the same button — and the model was asked for 140 citations
across the 45 actions it could legitimately declare. It failed, and the repair
round returned the identical 50 problems.

**What is aggregated is the requirement, never the actions.** Twelve clicks of
one button are twelve real acts: they may add twelve rows or increment a counter
twelve times, and nothing here decides they were redundant. The group keeps all
twelve segment IDs in chronological order, keeps the occurrence count, and keeps
the contiguous runs those occurrences fell into, so a later consumer can still
see a loop. One action may now discharge the whole group in one place, instead of
the model having to find twelve demands and answer each separately.

**The guard is not weakened - at all.** A flow is accepted on exactly the same
condition as before: every recorded interaction segment is cited by some action.
Dropping any one reference still fails, with exactly one problem. What
aggregation changes is what the model is *told*: a demand for a segment that
belongs to a fact recorded twelve times now says so and names all twelve, so one
action can discharge the whole group in one place. Before, 140 interactions were
demanded one at a time with nothing to indicate they amounted to 45 facts, and a
real run cited none of them.

**Three further guarantees.**

* Grouping is refused where identity is incomplete or ambiguous - a missing verb,
  role or name, or two controls on one screen sharing a role and a name - and
  each such interaction stays its own requirement.
* The count, the chronology and the contiguous runs stay in the evidence, so
  aggregation cannot hide how often something happened or where.
* Groups partition the interactions exactly: every segment belongs to one group,
  none to two, and none is lost.

Every fixture here is synthetic and generic. Nothing keys on a real site.
"""

import json
import uuid
from typing import Any

import pytest

from app.core.ids import make_segment_id
from app.flow.completeness import (
    CompletenessKind,
    SourceEvidence,
    check_completeness,
    check_interaction_coverage,
)
from app.ingestion.base import RawInput
from app.ingestion.registry import default_registry
from app.ingestion.segmentation import segment_document
from app.ingestion.walkthrough import screen_key_for
from app.schemas.enums import SourceConfidence
from app.schemas.flow import Action, Screen
from app.schemas.source import SourceRef, SourceSegment

HOST = "https://app.example.test"


# --- generic capture building --------------------------------------------------


class Walk:
    """Builds a synthetic capture. Generic: no site, no workflow template."""

    def __init__(self, start: str = "/") -> None:
        self.obs: list[dict[str, Any]] = []
        self.start = HOST + start
        #: One document id per walk, minted on first use and kept, so segment
        #: IDs are stable across repeated `segments()` and `evidence()` calls.
        #: A fresh id per call made the IDs from two calls incomparable.
        self._document_id: uuid.UUID | None = None
        self._segments: list[SourceSegment] | None = None

    def screen(self, path: str, controls: list[tuple[str, str]] = ()) -> "Walk":
        url = HOST + path
        self.obs.append(
            {
                "kind": "screen",
                "index": len(self.obs),
                "url": url,
                "screen_key": screen_key_for(url),
                "title": None,
                "headings": [],
                "controls": [{"role": r, "name": n} for r, n in controls],
                "links": [],
                "text": None,
            }
        )
        return self

    def act(self, path: str, verb: str, role: str, name: str, times: int = 1) -> "Walk":
        url = HOST + path
        for _ in range(times):
            self.obs.append(
                {
                    "kind": "action",
                    "index": len(self.obs),
                    "url": url,
                    "screen_key": screen_key_for(url),
                    "action": verb,
                    "target": {"role": role, "name": name, "selector": None},
                }
            )
        return self

    def nav(self, frm: str, to: str, trigger: int | None = None) -> "Walk":
        self.obs.append(
            {
                "kind": "navigation",
                "index": len(self.obs),
                "from_url": HOST + frm,
                "to_url": HOST + to,
                "from_screen_key": screen_key_for(HOST + frm),
                "to_screen_key": screen_key_for(HOST + to),
                "trigger_index": trigger,
            }
        )
        return self

    def segments(self) -> list[SourceSegment]:
        if self._segments is not None and len(self._segments) == len(self.obs):
            return self._segments
        capture = {
            "capture_version": 1,
            "start_url": self.start,
            "observations": self.obs,
            "metadata": {},
        }
        raw = RawInput(
            name="synthetic.walkthrough.json",
            content=json.dumps(capture).encode("utf-8"),
        )
        document = default_registry().select(raw).normalize(raw)
        if self._document_id is None:
            self._document_id = uuid.uuid4()
        document_id = self._document_id
        self._segments = [
            SourceSegment(
                segment_id=make_segment_id(document_id, d.ordinal),
                text=d.text,
                source_type=d.source_type,
                ordinal=d.ordinal,
                metadata=d.metadata,
            )
            for d in segment_document(document)
        ]
        return self._segments

    def evidence(self) -> SourceEvidence:
        return SourceEvidence.from_segments(self.segments())


def action(action_id: str, *segment_ids: str) -> Action:
    return Action(
        action_id=action_id,
        description=f"the user performs {action_id}",
        source_refs=[
            SourceRef(segment_id=s, confidence=SourceConfidence.EXPLICIT) for s in segment_ids
        ],
    )


def screen(screen_id: str, *actions: Action, anchor: str | None = None) -> Screen:
    refs = [SourceRef(segment_id=anchor, confidence=SourceConfidence.EXPLICIT)] if anchor else []
    return Screen(
        screen_id=screen_id,
        name=screen_id,
        elements=[],
        actions=list(actions),
        source_refs=refs,
    )


def interaction_ids(evidence: SourceEvidence, screen_key: str) -> list[str]:
    return sorted(s for s, k in evidence.interactions.items() if k == screen_key)


# --- 1. aggregation happens, and is enough -------------------------------------


def test_repeated_identical_interactions_are_one_requirement() -> None:
    walk = (
        Walk().screen("/", [("button", "Add row")]).act("/", "click", "button", "Add row", times=12)
    )
    evidence = walk.evidence()

    assert len(evidence.interactions) == 12, "every observation is still evidence"
    groups = evidence.interaction_groups
    assert len(groups) == 1
    assert groups[0].occurrences == 12
    assert len(groups[0].segment_ids) == 12


def test_one_action_can_discharge_a_whole_group() -> None:
    """The point of F1: one action, one place, twelve observations covered.

    The citations are still all twelve - the guard is unchanged - but they live
    on a single action instead of being scattered over twelve.
    """
    walk = (
        Walk().screen("/", [("button", "Add row")]).act("/", "click", "button", "Add row", times=12)
    )
    evidence = walk.evidence()
    group = evidence.interaction_groups[0]

    flow = [screen("s1", action("a1", *group.segment_ids), anchor=group.segment_ids[0])]
    assert check_interaction_coverage(flow, evidence) == []
    assert len(flow[0].actions) == 1, "one action for twelve observations"


def test_citing_only_some_members_still_fails() -> None:
    """Aggregation is not a loophole: a group is no licence to skip."""
    walk = (
        Walk().screen("/", [("button", "Add row")]).act("/", "click", "button", "Add row", times=12)
    )
    evidence = walk.evidence()
    group = evidence.interaction_groups[0]

    flow = [screen("s1", action("a1", group.segment_ids[0]), anchor=group.segment_ids[0])]
    problems = check_interaction_coverage(flow, evidence)
    assert len(problems) == 11, "the eleven uncited observations are still demanded"


def test_the_demand_names_the_whole_group_so_it_can_be_satisfied_at_once() -> None:
    """What actually changed: the guidance, not the guard."""
    walk = (
        Walk().screen("/", [("button", "Add row")]).act("/", "click", "button", "Add row", times=12)
    )
    evidence = walk.evidence()
    group = evidence.interaction_groups[0]

    problems = check_interaction_coverage([], evidence)
    assert problems, "nothing cited, so every observation is demanded"
    detail = problems[0].detail
    assert "12 recordings of the same fact" in detail
    for segment_id in group.segment_ids:
        assert segment_id in detail, "every member is named, so one action can cite all"


def test_citing_every_member_also_represents_it() -> None:
    """The pre-F1 shape must keep working — it was never wrong, only expensive."""
    walk = (
        Walk().screen("/", [("button", "Add row")]).act("/", "click", "button", "Add row", times=5)
    )
    evidence = walk.evidence()
    members = interaction_ids(evidence, "home")

    flow = [screen("s1", action("a1", *members), anchor=members[0])]
    assert check_interaction_coverage(flow, evidence) == []


def test_the_burden_falls_but_the_evidence_does_not() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "Add row"), ("textbox", "Quantity")])
        .act("/", "click", "button", "Add row", times=20)
        .act("/", "fill", "textbox", "Quantity", times=15)
    )
    evidence = walk.evidence()

    assert len(evidence.interactions) == 35, "no observation is discarded"
    assert len(evidence.interaction_groups) == 2, "two distinct facts"
    assert sum(g.occurrences for g in evidence.interaction_groups) == 35
    covered = {s for g in evidence.interaction_groups for s in g.segment_ids}
    assert covered == set(evidence.interactions), "every segment belongs to a group"


# --- 2. strictness: a dropped reference still fails -----------------------------


def test_an_entirely_uncited_group_fails_for_each_of_its_members() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "Add row"), ("button", "Remove row")])
        .act("/", "click", "button", "Add row", times=4)
        .act("/", "click", "button", "Remove row", times=3)
    )
    evidence = walk.evidence()
    groups = {g.target_name: g for g in evidence.interaction_groups}
    add = groups["Add row"]

    flow = [screen("s1", action("a1", *add.segment_ids), anchor=add.segment_ids[0])]
    problems = check_interaction_coverage(flow, evidence)

    assert {p.kind for p in problems} == {CompletenessKind.UNREPRESENTED_ACTION}
    assert len(problems) == 3, "Remove row was recorded three times"
    assert {p.segment_ids[0] for p in problems} == set(groups["Remove row"].segment_ids)


def test_dropping_any_one_citation_fails_with_exactly_one_problem() -> None:
    """The existing contract, restated over a group: the guard is the citations."""
    walk = Walk().screen("/", [("button", "Go")]).act("/", "click", "button", "Go", times=9)
    evidence = walk.evidence()
    group = evidence.interaction_groups[0]

    satisfied = [screen("s1", action("a1", *group.segment_ids), anchor=group.segment_ids[0])]
    assert check_interaction_coverage(satisfied, evidence) == []

    short = [screen("s1", action("a1", *group.segment_ids[:-1]), anchor=group.segment_ids[0])]
    problems = check_interaction_coverage(short, evidence)
    assert len(problems) == 1
    assert problems[0].segment_ids == (group.segment_ids[-1],)


def test_citing_nothing_at_all_fails_every_observation() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "A"), ("button", "B"), ("button", "C")])
        .act("/", "click", "button", "A", times=6)
        .act("/", "click", "button", "B", times=4)
        .act("/", "click", "button", "C")
    )
    evidence = walk.evidence()
    anchor = interaction_ids(evidence, "home")[0]

    problems = check_interaction_coverage([screen("s1", anchor=anchor)], evidence)
    assert len(problems) == 11, "every recorded interaction is still required"
    assert len({p.detail for p in problems}) == 11, "each names its own segment"


# --- 3. distinct facts are never merged ----------------------------------------


def test_a_different_verb_on_the_same_control_is_a_different_fact() -> None:
    """Checking and unchecking one box are two facts, not one repeated."""
    walk = (
        Walk()
        .screen("/", [("checkbox", "Agree")])
        .act("/", "check", "checkbox", "Agree")
        .act("/", "uncheck", "checkbox", "Agree")
    )
    evidence = walk.evidence()

    assert len(evidence.interaction_groups) == 2
    assert {g.verb for g in evidence.interaction_groups} == {"check", "uncheck"}


def test_a_different_role_with_the_same_name_is_a_different_fact() -> None:
    """Two controls can share a label and not be the same control."""
    walk = (
        Walk()
        .screen("/", [("button", "Search"), ("textbox", "Search")])
        .act("/", "click", "button", "Search", times=3)
        .act("/", "fill", "textbox", "Search", times=3)
    )
    evidence = walk.evidence()

    assert len(evidence.interaction_groups) == 2
    assert {g.target_role for g in evidence.interaction_groups} == {"button", "textbox"}


def test_similar_but_unequal_names_are_different_facts() -> None:
    """Identity is equality, never similarity — no fuzzy matching anywhere."""
    walk = (
        Walk()
        .screen("/", [("button", "Save"), ("button", "Save as"), ("button", "save")])
        .act("/", "click", "button", "Save", times=2)
        .act("/", "click", "button", "Save as", times=2)
        .act("/", "click", "button", "save", times=2)
    )
    evidence = walk.evidence()

    assert len(evidence.interaction_groups) == 3, "case and suffix are not the same name"


def test_the_same_control_on_two_screens_is_two_facts() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "Next")])
        .act("/", "click", "button", "Next", times=3)
        .nav("/", "/step-two")
        .screen("/step-two", [("button", "Next")])
        .act("/step-two", "click", "button", "Next", times=3)
    )
    evidence = walk.evidence()

    assert len(evidence.interaction_groups) == 2
    assert {g.screen_key for g in evidence.interaction_groups} == {"home", "step-two"}


def test_each_screen_s_group_must_be_cited_separately() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "Next")])
        .act("/", "click", "button", "Next", times=3)
        .nav("/", "/step-two")
        .screen("/step-two", [("button", "Next")])
        .act("/step-two", "click", "button", "Next", times=3)
    )
    evidence = walk.evidence()
    by_screen = {g.screen_key: g for g in evidence.interaction_groups}
    home = by_screen["home"]

    problems = check_interaction_coverage(
        [screen("s1", action("a1", *home.segment_ids), anchor=home.segment_ids[0])],
        evidence,
    )
    assert {p.screen_key for p in problems} == {"step-two"}
    assert len(problems) == 3


# --- 4. repeated acts keep their count and their chronology --------------------


def test_the_occurrence_count_is_preserved() -> None:
    """A counter incremented twelve times is not one increment."""
    walk = (
        Walk()
        .screen("/", [("button", "Increment")])
        .act("/", "click", "button", "Increment", times=12)
    )
    group = walk.evidence().interaction_groups[0]

    assert group.occurrences == 12
    assert len(group.segment_ids) == 12


def test_members_are_in_chronological_order() -> None:
    walk = Walk().screen("/", [("button", "Go")]).act("/", "click", "button", "Go", times=6)
    segments = walk.segments()
    group = SourceEvidence.from_segments(segments).interaction_groups[0]
    order = {s.segment_id: s.metadata["observation_index"] for s in segments}

    indexes = [order[s] for s in group.segment_ids]
    assert indexes == sorted(indexes), "chronology is preserved inside a group"


def test_separate_runs_of_the_same_act_are_recorded_as_runs() -> None:
    """A loop entered twice is two runs of one fact, and that stays visible."""
    walk = (
        Walk()
        .screen("/", [("button", "Add row"), ("button", "Save")])
        .act("/", "click", "button", "Add row", times=3)
        .act("/", "click", "button", "Save")
        .act("/", "click", "button", "Add row", times=2)
    )
    evidence = walk.evidence()
    add = next(g for g in evidence.interaction_groups if g.target_name == "Add row")

    assert add.occurrences == 5
    assert [len(run) for run in add.runs] == [3, 2], "two visits to the same loop"


def test_a_run_is_not_broken_by_an_interaction_on_another_screen() -> None:
    """Runs follow this group's own occurrences, not the global index."""
    walk = (
        Walk()
        .screen("/", [("button", "Add row")])
        .act("/", "click", "button", "Add row", times=2)
        .nav("/", "/other", None)
        .screen("/other", [("button", "Ping")])
        .act("/other", "click", "button", "Ping")
        .nav("/other", "/", None)
        .act("/", "click", "button", "Add row", times=2)
    )
    add = next(g for g in walk.evidence().interaction_groups if g.target_name == "Add row")
    assert add.occurrences == 4
    assert [len(run) for run in add.runs] == [2, 2]


# --- 5. ambiguity and missing identity are handled conservatively --------------


def test_two_controls_sharing_a_role_and_name_are_not_grouped() -> None:
    """The screen lists the collision, so the identity cannot be trusted.

    Two distinct controls that a page labels identically are indistinguishable in
    the metadata, so grouping their interactions could represent one by citing
    the other. Each therefore stays its own requirement — the pre-F1 behaviour,
    which is the safe direction.
    """
    walk = (
        Walk()
        .screen("/", [("button", "Delete"), ("button", "Delete")])
        .act("/", "click", "button", "Delete", times=4)
    )
    evidence = walk.evidence()

    assert len(evidence.interaction_groups) == 4, "one requirement per observation"
    assert all(g.occurrences == 1 for g in evidence.interaction_groups)
    assert all(not g.aggregated for g in evidence.interaction_groups)


def test_an_ambiguous_identity_is_demanded_per_observation() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "Delete"), ("button", "Delete")])
        .act("/", "click", "button", "Delete", times=4)
    )
    evidence = walk.evidence()
    members = interaction_ids(evidence, "home")

    one = [screen("s1", action("a1", members[0]), anchor=members[0])]
    assert len(check_interaction_coverage(one, evidence)) == 3, "the other three remain"

    every = [screen("s1", action("a1", *members), anchor=members[0])]
    assert check_interaction_coverage(every, evidence) == []


def test_an_unambiguous_screen_is_unaffected_by_a_collision_elsewhere() -> None:
    """Ambiguity is per screen, never global."""
    walk = (
        Walk()
        .screen("/", [("button", "Delete"), ("button", "Delete")])
        .act("/", "click", "button", "Delete", times=3)
        .nav("/", "/clean")
        .screen("/clean", [("button", "Delete")])
        .act("/clean", "click", "button", "Delete", times=3)
    )
    evidence = walk.evidence()
    ambiguous = [g for g in evidence.interaction_groups if g.screen_key == "home"]
    clean = [g for g in evidence.interaction_groups if g.screen_key == "clean"]

    assert len(ambiguous) == 3 and all(not g.aggregated for g in ambiguous)
    assert len(clean) == 1 and clean[0].occurrences == 3


def test_an_interaction_whose_target_is_unnamed_is_not_grouped() -> None:
    """Missing identity is handled conservatively, not guessed at."""
    document_id = uuid.uuid4()
    segments = [
        SourceSegment(
            segment_id=make_segment_id(document_id, ordinal),
            text=f"On screen home the user clicks something ({ordinal}).",
            source_type="html",  # type: ignore[arg-type]
            ordinal=ordinal,
            metadata={
                "observation_kind": "action",
                "observation_index": ordinal,
                "screen_key": "home",
                "url": HOST + "/",
                "action": "click",
                # No target_role / target_name at all.
            },
        )
        for ordinal in range(3)
    ]
    evidence = SourceEvidence.from_segments(segments)

    assert len(evidence.interaction_groups) == 3
    assert all(not g.aggregated for g in evidence.interaction_groups)


def test_an_interaction_with_no_recorded_verb_is_not_grouped() -> None:
    """A capture ingested before the verb was in metadata must not merge."""
    document_id = uuid.uuid4()
    segments = [
        SourceSegment(
            segment_id=make_segment_id(document_id, ordinal),
            text=f"On screen home the user acts ({ordinal}).",
            source_type="html",  # type: ignore[arg-type]
            ordinal=ordinal,
            metadata={
                "observation_kind": "action",
                "observation_index": ordinal,
                "screen_key": "home",
                "url": HOST + "/",
                "target_role": "button",
                "target_name": "Go",
            },
        )
        for ordinal in range(4)
    ]
    evidence = SourceEvidence.from_segments(segments)

    assert len(evidence.interaction_groups) == 4
    assert all(not g.aggregated for g in evidence.interaction_groups)


# --- 6. the rest of completeness is untouched ----------------------------------


def test_confidence_is_still_enforced_on_a_grouped_citation() -> None:
    """An `inferred` citation of a recorded interaction is still wrong."""
    walk = Walk().screen("/", [("button", "Go")]).act("/", "click", "button", "Go", times=5)
    evidence = walk.evidence()
    members = interaction_ids(evidence, "home")

    flow = [
        Screen(
            screen_id="s1",
            name="s1",
            elements=[],
            actions=[
                Action(
                    action_id="a1",
                    description="the user clicks Go",
                    source_refs=[
                        SourceRef(
                            segment_id=members[0],
                            confidence=SourceConfidence.INFERRED,
                            inference_reason="derived",
                        )
                    ],
                )
            ],
            source_refs=[SourceRef(segment_id=members[0], confidence=SourceConfidence.EXPLICIT)],
        )
    ]
    report = check_completeness(flow, evidence, screen_keys=["home"])
    assert CompletenessKind.DOWNGRADED_INTERACTION in {p.kind for p in report.problems}


def test_control_coverage_is_unaffected_by_grouping() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "Go"), ("textbox", "Name")])
        .act("/", "click", "button", "Go", times=7)
    )
    evidence = walk.evidence()
    group = evidence.interaction_groups[0]
    report = check_completeness(
        [screen("s1", action("a1", *group.segment_ids), anchor=group.segment_ids[0])],
        evidence,
        screen_keys=["home"],
    )
    kinds = {p.kind for p in report.problems}

    assert CompletenessKind.UNREPRESENTED_ACTION not in kinds, "the group is satisfied"
    assert CompletenessKind.UNREPRESENTED_CONTROL in kinds, "controls still demanded"


def test_the_reported_interaction_count_is_still_the_observation_count() -> None:
    """Diagnostics must keep saying what the source recorded, not what F1 grouped."""
    walk = Walk().screen("/", [("button", "Go")]).act("/", "click", "button", "Go", times=11)
    evidence = walk.evidence()
    report = check_completeness([], evidence, screen_keys=["home"])

    assert report.interaction_count == 11


def test_evidence_is_deterministic() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "A"), ("button", "B")])
        .act("/", "click", "button", "A", times=4)
        .act("/", "click", "button", "B", times=2)
        .act("/", "click", "button", "A", times=3)
    )
    segments = walk.segments()
    first = SourceEvidence.from_segments(segments).interaction_groups
    second = SourceEvidence.from_segments(segments).interaction_groups

    assert first == second


def test_a_capture_with_no_repeats_is_unchanged_by_f1() -> None:
    """The common small walkthrough must behave exactly as before."""
    walk = (
        Walk()
        .screen("/", [("textbox", "Email"), ("button", "Sign in")])
        .act("/", "fill", "textbox", "Email")
        .act("/", "click", "button", "Sign in")
        .nav("/", "/welcome", 2)
        .screen("/welcome", [])
    )
    evidence = walk.evidence()

    assert len(evidence.interaction_groups) == 2
    assert all(g.occurrences == 1 for g in evidence.interaction_groups)
    members = interaction_ids(evidence, "home")
    assert len(check_interaction_coverage([screen("s1", anchor=members[0])], evidence)) == 2


# --- 7. scale ------------------------------------------------------------------


def test_a_large_synthetic_capture_aggregates_proportionally() -> None:
    """Many screens, many repeats, generic shape - not the 219 fixture."""
    walk = Walk()
    for index in range(25):
        path = f"/screen-{index}"
        walk.screen(path, [("button", "Primary"), ("textbox", "Field")])
        walk.act(path, "click", "button", "Primary", times=10)
        walk.act(path, "fill", "textbox", "Field", times=6)
        if index:
            walk.nav(f"/screen-{index - 1}", path, None)
    evidence = walk.evidence()

    assert len(evidence.interactions) == 25 * 16, "400 interaction observations"
    assert len(evidence.interaction_groups) == 50, "two facts per screen"

    # 50 actions, each citing its own group in full, satisfy 400 observations.
    flow = [
        screen(
            f"s{position}",
            action(f"a{position}", *group.segment_ids),
            anchor=group.segment_ids[0],
        )
        for position, group in enumerate(evidence.interaction_groups)
    ]
    assert check_interaction_coverage(flow, evidence) == []
    assert sum(len(s.actions) for s in flow) == 50


def test_every_segment_of_a_large_capture_remains_addressable() -> None:
    walk = Walk()
    for index in range(10):
        path = f"/p-{index}"
        walk.screen(path, [("button", "Go")])
        walk.act(path, "click", "button", "Go", times=20)
    evidence = walk.evidence()

    grouped = [s for g in evidence.interaction_groups for s in g.segment_ids]
    assert len(grouped) == 200
    assert len(set(grouped)) == 200, "no segment is duplicated between groups"
    assert set(grouped) == set(evidence.interactions), "and none is lost"


@pytest.mark.parametrize("repeats", [1, 2, 5, 50, 200])
def test_one_action_suffices_at_any_repeat_count(repeats: int) -> None:
    """However often a fact was recorded, one action can carry all of it."""
    walk = Walk().screen("/", [("button", "Go")]).act("/", "click", "button", "Go", times=repeats)
    evidence = walk.evidence()
    group = evidence.interaction_groups[0]

    assert group.occurrences == repeats
    flow = [screen("s1", action("a1", *group.segment_ids), anchor=group.segment_ids[0])]
    assert check_interaction_coverage(flow, evidence) == []
    assert len(flow[0].actions) == 1


# --- 8. slicing the evidence keeps it consistent -------------------------------
#
# A per-screen stage checks one screen's slice. Narrowing `interactions` while
# leaving `interaction_groups` whole made that slice demand every other screen's
# facts, which failed thirty-six tests the first time this was written. The two
# have to move together, so that is an invariant with a test of its own.


def test_restricting_evidence_narrows_groups_with_interactions() -> None:
    walk = (
        Walk()
        .screen("/", [("button", "A"), ("button", "B")])
        .act("/", "click", "button", "A", times=5)
        .act("/", "click", "button", "B", times=3)
    )
    evidence = walk.evidence()
    first = next(g for g in evidence.interaction_groups if g.target_name == "A")

    sliced = evidence.restricted_to(first.segment_ids)

    assert set(sliced.interactions) == set(first.segment_ids)
    assert len(sliced.interaction_groups) == 1
    assert sliced.interaction_groups[0].segment_ids == first.segment_ids


def test_a_sliced_group_never_grows() -> None:
    walk = Walk().screen("/", [("button", "A")]).act("/", "click", "button", "A", times=9)
    evidence = walk.evidence()
    keep = evidence.interaction_groups[0].segment_ids[:4]

    sliced = evidence.restricted_to(keep)
    assert sliced.interaction_groups[0].segment_ids == keep
    assert sliced.interaction_groups[0].occurrences == 4


def test_slicing_to_nothing_leaves_no_requirement() -> None:
    walk = Walk().screen("/", [("button", "A")]).act("/", "click", "button", "A", times=4)
    sliced = walk.evidence().restricted_to([])

    assert sliced.interactions == {}
    assert sliced.interaction_groups == ()
    assert check_interaction_coverage([], sliced) == []


def test_slicing_keeps_groups_and_interactions_in_step() -> None:
    """The invariant itself, over every single-screen slice of a capture."""
    walk = Walk()
    for index in range(6):
        path = f"/s{index}"
        walk.screen(path, [("button", "Go")])
        walk.act(path, "click", "button", "Go", times=index + 1)
    evidence = walk.evidence()

    for group in evidence.interaction_groups:
        sliced = evidence.restricted_to(group.segment_ids)
        grouped = {s for g in sliced.interaction_groups for s in g.segment_ids}
        assert grouped == set(sliced.interactions), group.screen_key
        # And the slice demands only its own screen.
        problems = check_interaction_coverage([], sliced)
        assert {p.screen_key for p in problems} == {group.screen_key}
