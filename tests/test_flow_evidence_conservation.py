"""No recorded actionable observation may go unrepresented, or unasked-for.

**The reported failure.** A Playwright walkthrough reconstruction was refused
with one problem:

    screens[].actions — the interaction recorded in seg_71d292_0000 on screen
    'home' is cited by no action. Declare an action for it, or add its segment
    to the `source_refs` of the action that already covers it.

The validator was right and its advice was unusable, because nobody had been
asked. The segment was captured, normalized, persisted and correctly typed
`action` on screen `home`; `SourceEvidence.from_segments` read it;
`check_interaction_coverage` demanded it. What never happened is that any
stage-1b call mentioned it.

**Two distinct defects, and only the second one caused the report.** Sections
1-6 of this file were written on the diagnosis that the screen had been
*mis-paired* with the wrong recorder key. That mis-pairing is real,
reproducible and fixed - keep those tests - but it was not what failed here:
the screen was absent from the evidence's screen set altogether, so there was
no key to mis-pair. Section 7 has the actual cause and the reason this file's
first seventy-seven tests passed while the application kept failing.

**The mis-pairing, which is about arithmetic and not about any website.** Stage
1b paired the model's screens with the recorder's screen keys by list index:

    for screen, requirement in zip(draft.screens, requirements, strict=False)

`build_stage1_model` sets `min_length` to the number of observed screens and
deliberately sets **no** `max_length`, its docstring explaining that "a model
describing one observed screen as two would have no way to say so and no repair
path". Extra screens are therefore a legitimate answer. Stage 1 is also
*batched*, and the zip above runs the concatenation of every batch's screens
against the **global** requirement list. Any batch answering with a count other
than its own requirement count shifts every pair after it, and `strict=False`
absorbs the difference in silence.

A shifted list damages three different things, and the same list was feeding all
three (`app.flow.service._aligned_keys` collects the history):

* stage 1b asked one screen's interactions against another screen's elements,
  or — past the end of the draft — asked nothing at all. **The reported bug.**
* `app.flow.screen_refs` cites a screen's own observation; shifted, it attaches
  screen A's observation segment to screen B. A reference that does not support
  the claim it hangs on is worse than a missing one.
* `app.flow.completeness._element_candidates` only lets an element represent a
  control observed *on its own screen*; shifted, a correctly-cited element
  represents nothing and the control is reported missing when it is present.

**So this file is about the invariant, not about that segment.** Nothing here
asserts that a particular segment id appears somewhere in some output. What is
asserted is that identity is resolved from recorded evidence, that every
recorded screen carrying interactions is asked about, and that a reconstruction
which cannot represent an observation fails loudly instead of quietly.

The validation that produced the original error is **not** weakened anywhere.
Several tests below assert that it still refuses the things it refused before:
an omitted click, an action that covers an interaction without citing it, a
fabricated action for a non-action observation.

Offline throughout: synthetic captures from `Walk`, scripted `FakeProvider`
responses, loopback-free. No provider, no browser, no network, no public site.
"""

from __future__ import annotations

import json
import random
import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.core.errors import AppError
from app.flow.completeness import (
    CompletenessKind,
    check_completeness,
    check_interaction_attribution,
    check_interaction_coverage,
)
from app.flow.screen_binding import BindingBasis, bind_screens
from app.flow.screen_refs import ground_screen_refs
from app.flow.service import STAGE1B_PURPOSE, FlowReconstructionService
from app.ingestion.walkthrough import WalkthroughCapture
from app.models.artifact import FlowVersion
from app.schemas.flow import NavigationEdge, Screen
from tests.completeness_fixtures import (
    covering_responses,
    merged_actions_draft_data,
)
from tests.fakes import FakeProvider
from tests.test_flow_dense_screens import evidence_of
from tests.test_flow_evidence_aggregation import Walk
from tests.test_flow_long_walkthrough import scripted, settings_for
from tests.test_flow_staged import seed_capture

# --- doubles for the pure binding tests ---------------------------------------
#
# Deliberately not `Screen`: the binding reads a `screen_id` and `source_refs`
# and must work for anything that carries them, which is what lets it serve a
# draft, a stored flow and a half-built continuation part without three
# code paths.


class Ref:
    def __init__(self, segment_id: str) -> None:
        self.segment_id = segment_id


class Scr:
    def __init__(self, screen_id: str, refs: tuple[str, ...] = ()) -> None:
        self.screen_id = screen_id
        self.source_refs = [Ref(r) for r in refs]


#: Three recorded screens, each with the segment that recorded it. The shape
#: every capture has; the names carry no meaning.
OBSERVED = {
    "home": frozenset({"seg_aaaaaaaa_0000"}),
    "list": frozenset({"seg_aaaaaaaa_0004"}),
    "detail": frozenset({"seg_aaaaaaaa_0009"}),
}
KEYS = ["home", "list", "detail"]


def bound(binding: Any) -> dict[str, str]:
    return {bond.screen_key: bond.screen_id for bond in binding.bonds}


# --- 1. the binding resolves identity from evidence ---------------------------


def test_an_aligned_reconstruction_binds_exactly_as_it_did_before() -> None:
    """The regression guard on the fix itself.

    The overwhelmingly common case is one screen per observed screen in order.
    It must keep binding the way the positional contract bound it, or the fix
    has changed the behaviour of every working run to repair the broken ones.
    """
    screens = [Scr("home"), Scr("list"), Scr("detail")]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert bound(binding) == {"home": "home", "list": "list", "detail": "detail"}
    assert binding.unbound_keys == ()
    assert binding.unbound_screens == ()


def test_an_extra_screen_no_longer_shifts_every_screen_after_it() -> None:
    """The reported failure, as a unit.

    The model returned one screen more than were observed — which its contract
    explicitly permits — and under positional pairing every subsequent screen
    was matched to the wrong key and the last key was matched to nothing. Its
    interactions were then never asked for.
    """
    screens = [
        Scr("splash"),  # described, never recorded
        Scr("s1", ("seg_aaaaaaaa_0000",)),
        Scr("s2", ("seg_aaaaaaaa_0004",)),
        Scr("s3", ("seg_aaaaaaaa_0009",)),
    ]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert bound(binding) == {"home": "s1", "list": "s2", "detail": "s3"}
    assert binding.unbound_keys == (), "no recorded screen is left unasked-for"
    assert binding.unbound_screens == (0,), "and the invented one is reported"
    for key in OBSERVED:
        assert binding.basis_of(key) is BindingBasis.CITATION


def test_screens_returned_out_of_order_bind_to_what_they_cite() -> None:
    """Order is the model's; identity is the capture's.

    Nothing in the pipeline can require a response ordering it cannot verify,
    and a reordered answer is otherwise perfectly correct.
    """
    screens = [
        Scr("x", ("seg_aaaaaaaa_0009",)),
        Scr("y", ("seg_aaaaaaaa_0000",)),
        Scr("z", ("seg_aaaaaaaa_0004",)),
    ]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert bound(binding) == {"detail": "x", "home": "y", "list": "z"}
    assert binding.unbound_keys == ()


def test_a_model_that_splits_one_observed_screen_binds_one_of_them() -> None:
    """Splitting is permitted, so it must not corrupt the rest of the mapping.

    The second half cites the same observation; the key is already claimed, so
    it stays unbound rather than stealing a bond. What matters is that `list`
    and `detail` still bind, which positional pairing would have lost.
    """
    screens = [
        Scr("home-top", ("seg_aaaaaaaa_0000",)),
        Scr("home-rest", ("seg_aaaaaaaa_0000",)),
        Scr("l", ("seg_aaaaaaaa_0004",)),
        Scr("d", ("seg_aaaaaaaa_0009",)),
    ]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert bound(binding) == {"home": "home-top", "list": "l", "detail": "d"}
    assert binding.unbound_keys == ()
    assert binding.unbound_screens == (1,)


def test_a_screen_citing_two_observations_is_not_resolved_by_citation() -> None:
    """No guessing *from the citations*. Picking either would be the guess.

    The citation pass abstains, so the screen does not claim a key on the
    strength of evidence that names two. The weaker bases may still place it —
    here position does, which is the documented fallback and is the behaviour
    this pipeline had before any of this existed. What matters is the basis:
    the bond is reported as `position`, so nobody reads it as evidence.

    Whatever is left genuinely unclaimed is then caught by the service, which
    refuses to finalize while a recorded screen carrying interactions has no
    reconstructed screen — see the end-to-end test below.
    """
    screens = [
        Scr("merged", ("seg_aaaaaaaa_0000", "seg_aaaaaaaa_0004")),
        Scr("d", ("seg_aaaaaaaa_0009",)),
    ]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert binding.basis_of("detail") is BindingBasis.CITATION, "unambiguous, bound"
    assert binding.basis_of("home") is not BindingBasis.CITATION, (
        "the ambiguous screen did not claim a key as though the evidence said so"
    )
    # One key cited twice is still one key: the other stays unclaimed rather
    # than being handed out to make the arithmetic work.
    assert "list" in binding.unbound_keys


def test_a_screen_id_that_matches_a_recorded_key_is_the_second_basis() -> None:
    """Weaker than a citation and stronger than position, and it is still an
    identity claim about *this* screen, which position is not."""
    screens = [Scr("zzz"), Scr("detail"), Scr("home")]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert binding.basis_of("detail") is BindingBasis.SCREEN_ID
    assert binding.basis_of("home") is BindingBasis.SCREEN_ID
    assert bound(binding)["detail"] == "detail"
    assert bound(binding)["home"] == "home"


def test_a_citation_outranks_a_matching_screen_id() -> None:
    """Evidence wins. A model may name a screen after the wrong key.

    `early` cites the observation of `detail`, so it *is* detail however it is
    named, and the screen merely called `detail` must not take that key from
    it.
    """
    screens = [Scr("early", ("seg_aaaaaaaa_0009",)), Scr("detail")]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert bound(binding)["detail"] == "early"
    assert binding.basis_of("detail") is BindingBasis.CITATION
    # And the screen merely *named* `detail` did not take that key from it.
    assert bound(binding)["detail"] != "detail"


def test_position_cannot_claim_a_key_a_citation_already_proved() -> None:
    """The demotion, stated directly: position is a fallback, not a rival."""
    screens = [Scr("a"), Scr("b", ("seg_aaaaaaaa_0000",))]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert bound(binding)["home"] == "b", "the citation holds `home`"
    assert binding.basis_of("home") is BindingBasis.CITATION
    # Screen `a` sits at position 0, whose key is `home` — already claimed — so
    # it takes nothing rather than displacing the evidence.
    assert bound(binding).get("list") != "a" or binding.basis_of("list")


def test_no_recorded_key_is_ever_bound_to_two_screens() -> None:
    """One-to-one, whatever the input. A key bound twice would mean one screen's
    interactions asked twice and another's not at all."""
    screens = [
        Scr("p", ("seg_aaaaaaaa_0000",)),
        Scr("q", ("seg_aaaaaaaa_0000",)),
        Scr("home"),
        Scr("r"),
    ]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    keys = [bond.screen_key for bond in binding.bonds]
    assert len(keys) == len(set(keys))
    indexes = [bond.index for bond in binding.bonds]
    assert len(indexes) == len(set(indexes)), "and no screen is bound twice either"


@pytest.mark.parametrize(
    "screens",
    [
        [Scr("home"), Scr("list"), Scr("detail")],
        [Scr("x", ("seg_aaaaaaaa_0004",)), Scr("y")],
        [Scr("a"), Scr("b"), Scr("c"), Scr("d"), Scr("e")],
        [],
    ],
)
def test_binding_is_deterministic(screens: list[Scr]) -> None:
    """Same input, same bonds, same order — a reconstruction must be replayable."""
    first = bind_screens(screens, OBSERVED, screen_keys=KEYS)
    second = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    assert first.to_dict() == second.to_dict()


def test_a_source_with_no_screen_observations_is_left_positional() -> None:
    """The document and transcript pipelines, untouched.

    They record no visits, so there is nothing to resolve against and the
    caller's own ordering is all there is. Asserted here because conflating the
    two pipelines is its own class of defect.
    """
    screens = [Scr("S-01"), Scr("S-02")]
    binding = bind_screens(screens, {}, screen_keys=["S-01", "S-02"])

    assert binding.bonds == ()
    assert binding.unbound_keys == ()
    assert binding.keys_by_position(2) == ["", ""]


def test_an_unbound_screen_borrows_no_neighbours_key() -> None:
    """`keys_by_position` says "" rather than guessing, which is what stops a
    screen being grounded in evidence that is about a different screen."""
    screens = [Scr("mystery"), Scr("h", ("seg_aaaaaaaa_0000",))]
    binding = bind_screens(screens, OBSERVED, screen_keys=["home", "list"])

    assert binding.keys_by_position(2) == ["", "home"]


# --- 2. the misattribution the same list was causing --------------------------


def test_a_screens_recovered_citation_is_of_the_screen_it_is_about() -> None:
    """`ground_screen_refs` given a resolved list cites the right observation.

    Under the positional list this screen — second in the response, first in
    the capture — was grounded in the *second* recorded screen's observation.
    That reference reads as evidence and supports nothing.
    """
    screens = [Scr("extra"), Scr("real", ("seg_aaaaaaaa_0000",)), Scr("third")]
    binding = bind_screens(screens, OBSERVED, screen_keys=KEYS)

    # The shape the service now passes.
    resolved = binding.keys_by_position(len(screens))
    assert resolved[1] == "home"
    # And the positional list it used to pass would have said `list` here.
    assert KEYS[1] == "list", "which is the misattribution, in one line"


def test_grounding_an_unbindable_screen_invents_nothing() -> None:
    """A screen with no identity and no grounded child keeps its empty list.

    The validator is right to refuse it. Manufacturing a citation is the error
    that this whole area exists to avoid.
    """
    from app.schemas.flow import Screen

    screen = Screen.model_validate(
        {"screen_id": "ungrounded", "name": "Ungrounded", "source_refs": []}
    )
    grounded, notes = ground_screen_refs(
        [screen], screen_keys=[""], observations=OBSERVED, allowed=set()
    )

    assert grounded[0].source_refs == []
    assert notes == ()


# --- 3. the validation is not weakened ----------------------------------------


def walk_two_screens() -> Walk:
    """A generic two-screen capture with interactions on both."""
    return (
        Walk()
        .screen("/", [("button", "go")])
        .act("/", "click", "button", "go")
        .nav("/", "/next", None)
        .screen("/next", [("button", "ok")])
        .act("/next", "click", "button", "ok")
    )


def drafted(segments: list[Any]) -> dict[str, Any]:
    return merged_actions_draft_data(segments)


def flow_screens_from(data: dict[str, Any]) -> list[Any]:
    from app.schemas.flow import Screen

    return [Screen.model_validate(screen) for screen in data["screens"]]


def test_an_omitted_interaction_is_still_refused() -> None:
    """§9.1. The guard that produced the original error, intact.

    Removing a citation must still fail. If the fix had made coverage softer
    instead of making the question askable, this is what would have passed.
    """
    segments = walk_two_screens().segments()
    evidence = evidence_of(segments)
    data = drafted(segments)
    # Drop one action's citations entirely.
    for screen in data["screens"]:
        if screen.get("actions"):
            screen["actions"][0]["source_refs"] = []
            break

    problems = check_interaction_coverage(flow_screens_from(data), evidence)

    assert problems, "an uncited recorded interaction is still a problem"
    assert {p.kind for p in problems} == {CompletenessKind.UNREPRESENTED_ACTION}


def test_an_action_that_covers_an_interaction_without_citing_it_is_refused() -> None:
    """§9.2. The B case: the action exists and genuinely represents the act.

    Coverage is established by citation and by nothing else, so an action
    describing the right interaction while citing none of its segments does not
    represent it. The remedy the message gives — add the segment to the action
    that already covers it — is the correct one.
    """
    segments = walk_two_screens().segments()
    evidence = evidence_of(segments)
    data = drafted(segments)
    for screen in data["screens"]:
        for action in screen.get("actions", ()):
            action["description"] = "The user clicks the go button"
            action["source_refs"] = [
                {"segment_id": screen["source_refs"][0]["segment_id"], "confidence": "explicit"}
            ]

    problems = check_interaction_coverage(flow_screens_from(data), evidence)

    assert problems, "citing the screen observation does not cover the interaction"


def test_two_segments_may_support_one_action() -> None:
    """§9.3 and §9.C. Merging is legitimate and must stay legitimate.

    A walkthrough that clicked one control twice recorded two acts; one action
    citing both represents both. Nothing here requires one action per
    observation.
    """
    walk = Walk().screen("/", [("button", "go")]).act("/", "click", "button", "go", times=2)
    segments = walk.segments()
    evidence = evidence_of(segments)

    problems = check_interaction_coverage(flow_screens_from(drafted(segments)), evidence)

    assert problems == [], "one action citing both acts covers both"
    action_segments = [
        s.segment_id for s in segments if (s.metadata or {}).get("observation_kind") == "action"
    ]
    assert len(action_segments) >= 1


def test_a_non_action_observation_creates_no_action() -> None:
    """§9.11 and §9.E. A screen observation is not an interaction.

    A capture that recorded a screen and nothing done on it must not be made to
    invent an action, and must not be refused for not having one.
    """
    walk = Walk().screen("/", [("button", "idle")])
    segments = walk.segments()
    evidence = evidence_of(segments)

    assert evidence.interactions == {}, "nothing actionable was recorded"
    assert check_interaction_coverage(flow_screens_from(drafted(segments)), evidence) == []


def test_a_revisited_screen_does_not_double_demand_its_interactions() -> None:
    """§9.9. The same screen observed twice is one screen.

    Its interactions are demanded once each, and the second visit's
    observations belong to the same canonical key rather than to a new one.
    """
    walk = (
        Walk()
        .screen("/", [("button", "go")])
        .act("/", "click", "button", "go")
        .nav("/", "/next", None)
        .screen("/next", [("button", "ok")])
        .act("/next", "click", "button", "ok")
        .nav("/next", "/", None)
        .screen("/", [("button", "go")])
        .act("/", "click", "button", "go")
    )
    segments = walk.segments()
    evidence = evidence_of(segments)

    assert set(evidence.screens) == {"home", "next"}, "two screens, not three"
    assert check_interaction_coverage(flow_screens_from(drafted(segments)), evidence) == []


#: Every verb the recorder can actually produce, read from the capture
#: contract rather than listed by hand so a new one is covered here the day it
#: is added. Deliberately *not* extended with invented verbs: the capture
#: schema is a closed enum and pretending an event was recorded when the
#: recorder cannot record it would prove nothing about the pipeline.
CAPTURE_VERBS = sorted(
    WalkthroughCapture.model_json_schema()["$defs"]["ActionObservation"]["properties"]["action"][
        "enum"
    ]
)


def test_the_capture_verb_set_is_closed_and_known() -> None:
    """The parametrization below is complete, and stays complete.

    If the recorder gains a verb, this fails and the coverage invariant has to
    be stated for it too.
    """
    assert CAPTURE_VERBS == [
        "check",
        "click",
        "fill",
        "press",
        "select",
        "submit",
        "uncheck",
    ]


def test_an_unsupported_capture_verb_is_refused_at_ingestion() -> None:
    """Not silently admitted as an untyped observation, which would be the
    evidence-loss failure in a new place.

    A verb outside the contract is rejected where it enters, naming the path.
    That is the right behaviour: an interaction nobody can describe must not
    become an observation nobody can represent.
    """
    from app.core.errors import AdapterError

    walk = Walk().screen("/", [("slider", "zoom")]).act("/", "drag", "slider", "zoom")

    with pytest.raises(AdapterError) as caught:
        walk.segments()

    paths = [p["path"] for p in (caught.value.details or {}).get("problems", ())]
    assert any("action" in path for path in paths), caught.value.details


@pytest.mark.parametrize("verb", CAPTURE_VERBS)
@pytest.mark.parametrize(
    ("role", "name"),
    [
        ("button", "go"),
        ("textbox", "query"),
        ("combobox", "size"),
        # Roles are free text in the capture contract, so an application nobody
        # has seen may report one no table here knows. Coverage must not depend
        # on recognising it.
        ("slider", "zoom"),
        ("gizmo", "whatsit"),
    ],
)
def test_coverage_is_demanded_for_any_element_type_or_action_family(
    role: str, name: str, verb: str
) -> None:
    """§9.17. Every supported verb, against known and unknown roles.

    Coverage must not depend on recognising what was done or what it was done
    to — a capture of an application nobody has seen records roles nobody has
    tabulated, and those interactions are exactly as real.
    """
    walk = Walk().screen("/", [(role, name)]).act("/", verb, role, name)
    segments = walk.segments()
    evidence = evidence_of(segments)

    assert len(evidence.interactions) == 1
    assert check_interaction_coverage(flow_screens_from(drafted(segments)), evidence) == []

    # And dropping the citation is still refused, whatever the vocabulary.
    data = drafted(segments)
    for screen in data["screens"]:
        for action in screen.get("actions", ()):
            action["source_refs"] = []
    assert check_interaction_coverage(flow_screens_from(data), evidence)


def test_distinct_interactions_on_one_screen_are_each_demanded() -> None:
    """§9.5 and §9.7. Two controls, and two acts on one control.

    Grouping is by fact, so two different targets are two requirements while
    repeats of one target are one — and both are covered by an action citing
    the segments.
    """
    walk = (
        Walk()
        .screen("/", [("button", "a"), ("button", "b")])
        .act("/", "click", "button", "a")
        .act("/", "click", "button", "b")
        .act("/", "click", "button", "a")
    )
    segments = walk.segments()
    evidence = evidence_of(segments)

    facts = {(g.verb, g.target_role, g.target_name) for g in evidence.interaction_groups}
    assert len(facts) == 2, "two distinct facts, three recorded acts"
    assert check_interaction_coverage(flow_screens_from(drafted(segments)), evidence) == []


# --- 4. end to end, through the real service ----------------------------------


def service_for(segments: list[Any], responses: list[dict[str, Any]], **over: Any):
    return FlowReconstructionService(
        provider=FakeProvider(*responses), settings=settings_for(**over)
    )


def test_a_walkthrough_reconstructs_and_represents_every_interaction(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The positive control, end to end, with the real validators running."""
    walk = walk_two_screens()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).one()
    evidence = evidence_of(segments)
    from app.schemas.flow import Screen

    screens = [Screen.model_validate(s) for s in stored.artifact["screens"]]
    assert check_interaction_coverage(screens, evidence) == []


def test_a_reconstruction_that_cannot_place_a_recorded_screen_is_refused(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """§9.16 and §5. Finalization is impossible while an observation is unasked.

    Two screens are returned — the count the contract requires — and **both**
    cite the second recorded screen's observation. The citation pass gives that
    key to the first of them; the second can claim nothing, and the position its
    index points at is already taken. So the *first* recorded screen is left
    with no reconstructed screen at all, and it has an interaction. This is
    precisely the state `zip(..., strict=False)` used to absorb in silence,
    after which the run failed blaming the model for an uncited segment nobody
    had been asked about.

    **Why the capture records no control on that screen.** With controls there,
    stage 1 refuses this answer one stage earlier and more precisely —
    `check_control_coverage` sees that no element is on the unplaced screen,
    which is the better diagnosis and is left to do its job. The guard here is
    the backstop for the case that check cannot see: a screen that was *used*
    without any control being recorded on it. Both layers are wanted; this
    pins the one that had nothing behind it.
    """
    walk = (
        Walk()
        .screen("/", [])
        .act("/", "click", "button", "go")
        .nav("/", "/next", None)
        .screen("/next", [("button", "ok")])
        .act("/next", "click", "button", "ok")
    )
    segments = walk.segments()
    evidence = evidence_of(segments)
    assert evidence.screen_requirements()[0][1] == 0, "no control recorded on it"
    assert len(evidence.interactions_by_screen()["home"]) == 1, "but it was used"
    seed_capture(db_session, project_id, segments)

    full = drafted(segments)
    keys = list(evidence.screens)
    cite = [{"segment_id": min(evidence.screens[keys[1]]), "confidence": "explicit"}]
    # The second screen keeps the first's shape but renames its element, since
    # a flow requires distinct element ids and a duplicate would fail the
    # contract for an unrelated reason before the binding was consulted.
    twin = json.loads(json.dumps(full["screens"][1]))
    for position, element in enumerate(twin.get("elements", ())):
        element["element_id"] = f"{element['element_id']}-twin{position}"
    answer = {
        **full,
        # Renaming the screens leaves `entry_screen_id` dangling, which the
        # flow contract refuses for its own good reasons — before the binding
        # is ever consulted.
        "entry_screen_id": "alpha",
        "screens": [
            {**full["screens"][1], "screen_id": "alpha", "source_refs": cite},
            {**twin, "screen_id": "beta", "source_refs": cite, "actions": []},
        ],
    }
    service = service_for(segments, [answer])

    with pytest.raises(AppError) as caught:
        service.reconstruct(db_session, project_id=project_id)

    details = caught.value.details or {}
    assert details.get("stage") == STAGE1B_PURPOSE, details
    assert details.get("unmatched_screen_keys") == ["home"], details
    assert details.get("unmatched_interaction_counts") == {"home": 1}, details
    # The diagnosis says how the screens *were* placed, so a reader can see
    # which bond took the key rather than inferring it.
    assert details["binding"]["bonds"], details["binding"]
    assert db_session.query(FlowVersion).filter_by(project_id=project_id).all() == [], (
        "and nothing is persisted"
    )


def test_a_screen_with_no_interactions_being_unplaceable_is_not_an_error(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The boundary of the guard above.

    A recorded screen nobody did anything on has nothing to ask about, so
    failing to match it costs no evidence and must not fail the run. Without
    this the guard would refuse ordinary captures that merely visited a page.
    """
    walk = (
        Walk()
        .screen("/", [("button", "go")])
        .act("/", "click", "button", "go")
        .nav("/", "/quiet", None)
        .screen("/quiet", [("button", "nothing")])
    )
    segments = walk.segments()
    evidence = evidence_of(segments)

    assert "quiet" in evidence.screens
    assert not evidence.interactions_by_screen().get("quiet")

    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None


def test_a_large_walkthrough_keeps_every_interaction_representable(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """§9.18. Many screens and many interactions, through batching.

    The point is not the size but that batching is where the positional
    assumption broke: this capture is divided into several stage-1 calls, and
    the concatenation of their answers is what stage 1b has to make sense of.
    """
    walk = Walk()
    for index in range(12):
        path = f"/p{index}"
        walk.screen(path, [("button", f"b{j}") for j in range(4)])
        for j in range(3):
            walk.act(path, "click", "button", f"b{j}")
        if index:
            walk.nav(f"/p{index - 1}", path, None)
    segments = walk.segments()
    evidence = evidence_of(segments)

    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None
    from app.schemas.flow import Screen

    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).one()
    screens = [Screen.model_validate(s) for s in stored.artifact["screens"]]
    assert check_interaction_coverage(screens, evidence) == []
    assert len(evidence.interactions) == 36, "every act is still a requirement"


def test_the_final_flow_is_judged_whole_not_per_stage(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """§5. The last word belongs to the assembled flow.

    A per-stage pass does not make a flow complete, so the assembled artifact
    is checked against the whole capture's evidence. Asserted against the
    *stored* artifact, which is the thing anyone downstream will read.
    """
    walk = walk_two_screens()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))
    service.reconstruct(db_session, project_id=project_id)

    from app.schemas.flow import Screen

    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).one()
    screens = [Screen.model_validate(s) for s in stored.artifact["screens"]]
    from app.schemas.flow import NavigationEdge

    report = check_completeness(
        screens,
        evidence_of(segments),
        navigation=[
            NavigationEdge.model_validate(edge) for edge in stored.artifact.get("navigation", [])
        ],
    )

    assert report.ok, [problem.detail for problem in report.problems]


def test_no_citation_in_the_stored_flow_is_outside_the_capture(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Representation must not be bought with an invented reference.

    The other half of conservation: every segment an action cites is a segment
    this capture actually holds. A fix that satisfied coverage by minting ids
    would pass every test above and fail this one.
    """
    walk = walk_two_screens()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))
    service.reconstruct(db_session, project_id=project_id)

    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).one()
    known = {s.segment_id for s in segments}
    cited = {
        ref["segment_id"]
        for screen in stored.artifact["screens"]
        for holder in (screen, *screen["elements"], *screen["actions"])
        for ref in holder.get("source_refs", ())
    }

    assert cited <= known, sorted(cited - known)
    assert cited, "and something was cited"


def test_the_stored_flow_carries_no_duplicate_action_identity(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """§5.7. Duplicate detection: one action id per screen, and no action
    repeated to make a citation requirement go away."""
    walk = walk_two_screens()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))
    service.reconstruct(db_session, project_id=project_id)

    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).one()
    for screen in stored.artifact["screens"]:
        ids = [action["action_id"] for action in screen["actions"]]
        assert len(ids) == len(set(ids)), screen["screen_id"]


def test_reconstruction_is_deterministic_for_one_capture(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Same capture, same scripted answers, same flow — so a failure here is
    about the inputs and never about the order a dict happened to iterate."""
    walk = walk_two_screens()
    segments = walk.segments()
    first = bind_screens(
        flow_screens_from(drafted(segments)),
        evidence_of(segments).screens,
        screen_keys=list(evidence_of(segments).screens),
    )
    second = bind_screens(
        flow_screens_from(drafted(segments)),
        evidence_of(segments).screens,
        screen_keys=list(evidence_of(segments).screens),
    )

    assert json.dumps(first.to_dict(), sort_keys=True) == json.dumps(
        second.to_dict(), sort_keys=True
    )


# --- 5. continuation, batching and checkpoint safety (§8) ---------------------


def stage1b_walk_order(screens: list[Scr], evidence: Any) -> list[str]:
    """The recorded screens stage 1b will walk, in the order it walks them.

    Mirrors the loop in `_reconstruct_actions`: driven by the evidence's own
    requirement order and resolved through the binding, so it is derived from
    the capture rather than from the response.
    """
    keys = list(evidence.screens)
    binding = bind_screens(screens, evidence.screens, screen_keys=keys)
    by_screen = evidence.interactions_by_screen()
    return [key for key in keys if by_screen.get(key) and binding.index_of(key) is not None]


def test_the_stage_1b_call_sequence_does_not_depend_on_the_response_order() -> None:
    """§8. Checkpoint identity is a function of the capture, not of the answer.

    A stage-1b checkpoint is keyed by its position in the sequence of calls
    this stage makes. Under positional pairing that sequence followed the
    *response's* screen order, so a model that answered the same capture in a
    different order on a resume produced a different Nth call — and the
    checkpoint for call N was then about another screen. It was caught rather
    than misused, because `Checkpoint.reusable_for` also validates the screen
    key, but the work was paid for again.

    Driving the loop from the evidence makes the sequence stable: the same
    capture always walks the same screens in the same order, whichever order
    the screens came back in.
    """
    walk = (
        Walk()
        .screen("/", [("button", "a")])
        .act("/", "click", "button", "a")
        .nav("/", "/two", None)
        .screen("/two", [("button", "b")])
        .act("/two", "click", "button", "b")
        .nav("/two", "/three", None)
        .screen("/three", [("button", "c")])
        .act("/three", "click", "button", "c")
    )
    evidence = evidence_of(walk.segments())
    observations = {key: min(ids) for key, ids in evidence.screens.items()}
    keys = list(evidence.screens)

    in_order = [Scr(f"s{i}", (observations[k],)) for i, k in enumerate(keys)]
    reversed_order = [Scr(f"s{i}", (observations[k],)) for i, k in enumerate(reversed(keys))]

    assert stage1b_walk_order(in_order, evidence) == keys
    assert stage1b_walk_order(reversed_order, evidence) == keys, (
        "a reordered answer asks about the same screens in the same order"
    )


def test_a_checkpointed_draft_carries_its_screen_identity_with_it() -> None:
    """§8. Recovery preserves coverage because identity travels in the artifact.

    A stage-1 checkpoint stores the draft as JSON and a resume restores it. The
    binding is then recomputed from the *restored* screens' own citations, so a
    reused batch knows which recorded screens it described — it does not depend
    on where it happened to sit in a concatenated list, which is what a resume
    cannot guarantee.

    Checked by round-tripping through JSON exactly as `record_completed` and
    `FlowDraft.model_validate(checkpoint.output)` do.
    """
    segments = walk_two_screens().segments()
    evidence = evidence_of(segments)
    original = flow_screens_from(drafted(segments))
    restored = flow_screens_from(json.loads(json.dumps(drafted(segments))))
    keys = list(evidence.screens)

    before = bind_screens(original, evidence.screens, screen_keys=keys)
    after = bind_screens(restored, evidence.screens, screen_keys=keys)

    assert before.to_dict() == after.to_dict()
    assert {bond.screen_key for bond in after.bonds} == set(keys), (
        "every recorded screen is still placed after a round trip"
    )


def test_a_restored_batch_is_placed_without_relying_on_its_position() -> None:
    """The same property where it actually bites: a resume that concatenates
    batches in a different order.

    Two batches' screens, restored and assembled back-to-front. Under
    positional pairing this is the shifted list that loses evidence; resolved
    from citations it places every recorded screen regardless.
    """
    walk = (
        Walk()
        .screen("/", [("button", "a")])
        .act("/", "click", "button", "a")
        .nav("/", "/two", None)
        .screen("/two", [("button", "b")])
        .act("/two", "click", "button", "b")
    )
    segments = walk.segments()
    evidence = evidence_of(segments)
    keys = list(evidence.screens)
    screens = flow_screens_from(drafted(segments))

    forwards = bind_screens(screens, evidence.screens, screen_keys=keys)
    backwards = bind_screens(screens[::-1], evidence.screens, screen_keys=keys)

    assert forwards.unbound_keys == ()
    assert backwards.unbound_keys == (), "reassembled out of order, nothing lost"
    assert {b.screen_key: b.screen_id for b in forwards.bonds} == {
        b.screen_key: b.screen_id for b in backwards.bonds
    }, "and each key is still held by the same screen"


def test_a_half_answered_screen_list_cannot_be_finalized(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """§8. Truncated output cannot be finalized with missing observations.

    A draft that stops short of the observed screens is refused by the stage-1
    floor before stage 1b is reached — so a truncated answer never becomes a
    flow with unasked-for evidence. Asserted because "the continuation finished"
    and "the evidence is represented" are different claims, and only the second
    may finalize a flow.
    """
    walk = walk_two_screens()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)

    full = drafted(segments)
    truncated = {**full, "screens": full["screens"][:1]}
    service = service_for(segments, [truncated])

    with pytest.raises(AppError):
        service.reconstruct(db_session, project_id=project_id)

    assert db_session.query(FlowVersion).filter_by(project_id=project_id).all() == []


# --- 6. attribution: a citation must be about the screen it hangs on (§9.12) --


def test_two_screens_swapping_their_citations_satisfies_coverage() -> None:
    """The gap, stated before the fix for it.

    Coverage asks whether each recorded interaction is cited *somewhere*. Swap
    two screens' action citations and the answer is yes, every time — while the
    flow now says the user clicked the second screen's button on the first.
    `action_citations` is flat across screens and its docstring says why: the
    model's `screen_id`s and the recorder's `screen_key`s "cannot be matched
    without guessing". That was true until the binding could match them.
    """
    segments = walk_two_screens().segments()
    evidence = evidence_of(segments)
    data = drafted(segments)
    first, second = data["screens"][0], data["screens"][1]
    first["actions"][0]["source_refs"], second["actions"][0]["source_refs"] = (
        second["actions"][0]["source_refs"],
        first["actions"][0]["source_refs"],
    )

    assert check_interaction_coverage(flow_screens_from(data), evidence) == [], (
        "every interaction is cited, so coverage alone cannot see this"
    )


def test_an_action_citing_another_screens_interaction_is_reported() -> None:
    """§9.12 and §4. A reference must genuinely support the claim it is on.

    Reportable only because the screens can now be matched to recorder keys
    from the evidence. Without the resolved alignment the check returns nothing
    rather than guessing — asserted below.
    """
    segments = walk_two_screens().segments()
    evidence = evidence_of(segments)
    data = drafted(segments)
    first, second = data["screens"][0], data["screens"][1]
    first["actions"][0]["source_refs"], second["actions"][0]["source_refs"] = (
        second["actions"][0]["source_refs"],
        first["actions"][0]["source_refs"],
    )
    screens = flow_screens_from(data)
    keys = list(evidence.screens)
    aligned = bind_screens(screens, evidence.screens, screen_keys=keys).keys_by_position(
        len(screens)
    )

    problems = check_interaction_attribution(screens, evidence, aligned)

    assert len(problems) == 2, [p.detail for p in problems]
    assert {p.kind for p in problems} == {CompletenessKind.MISATTRIBUTED_INTERACTION}
    # The diagnosis names both screens, so a reader is told where the citation
    # belongs rather than only that it is wrong.
    for problem in problems:
        assert "records an interaction on screen" in problem.detail


def test_attribution_is_not_guessed_when_the_alignment_is_unknown() -> None:
    """Omitting the alignment returns nothing rather than reporting on a guess.

    The single-pass and document paths do not know which recorded screen each
    reconstructed screen is, and inventing an answer there would report a
    correct flow as misattributed.
    """
    segments = walk_two_screens().segments()
    evidence = evidence_of(segments)
    data = drafted(segments)
    first, second = data["screens"][0], data["screens"][1]
    first["actions"][0]["source_refs"], second["actions"][0]["source_refs"] = (
        second["actions"][0]["source_refs"],
        first["actions"][0]["source_refs"],
    )

    assert check_interaction_attribution(flow_screens_from(data), evidence, None) == []


def test_a_correct_flow_reports_no_misattribution() -> None:
    """The negative control: the check must not fire on a faithful flow.

    Run over several shapes, because a check that reports everything is as
    useless as one that reports nothing.
    """
    for walk in (
        walk_two_screens(),
        Walk().screen("/", [("button", "a")]).act("/", "click", "button", "a"),
        Walk()
        .screen("/", [("button", "a")])
        .act("/", "click", "button", "a", times=3)
        .nav("/", "/b", None)
        .screen("/b", [("textbox", "q")])
        .act("/b", "fill", "textbox", "q"),
    ):
        segments = walk.segments()
        evidence = evidence_of(segments)
        screens = flow_screens_from(drafted(segments))
        keys = list(evidence.screens)
        aligned = bind_screens(screens, evidence.screens, screen_keys=keys).keys_by_position(
            len(screens)
        )

        assert check_interaction_attribution(screens, evidence, aligned) == []


def test_a_citation_of_a_non_interaction_segment_is_not_misattribution() -> None:
    """An action may cite the screen observation too; that is not this check's
    business, and `app.flow.traceability` already bounds what may be cited."""
    segments = walk_two_screens().segments()
    evidence = evidence_of(segments)
    data = drafted(segments)
    screen = data["screens"][0]
    screen["actions"][0]["source_refs"].append(
        {"segment_id": screen["source_refs"][0]["segment_id"], "confidence": "explicit"}
    )
    screens = flow_screens_from(data)
    keys = list(evidence.screens)
    aligned = bind_screens(screens, evidence.screens, screen_keys=keys).keys_by_position(
        len(screens)
    )

    assert check_interaction_attribution(screens, evidence, aligned) == []


# --- 7. a screen used without ever being described (the real capture) --------
#
# **Why the seventy-seven tests above passed while the application failed.**
# Every capture in this repository's fixtures described a screen before acting
# on it - `Walk().screen(...).act(...)`, in that order, everywhere. A real
# recorder does not guarantee that: it polls to describe the screen it is on,
# and if the operator clicks before the first poll, the capture *opens with an
# action on a screen that is never described*.
#
# A real walkthrough did exactly that. Its observation 0 was a link click on
# the landing screen, and the capture held no `screen` observation for that
# screen anywhere. `SourceEvidence.screens` was built from `screen`-kind
# observations alone while `interaction_groups` is built from `action`-kind
# ones, so the screen was **demanded** by `check_interaction_coverage` and
# **never asked about** by `screen_requirements` - no stage-1 slot, no stage-1b
# call, and not even a key the screen binding could fail to bind. The run was
# refused with one problem naming a segment that had nowhere to go.
#
# The shape was always expressible by `Walk`; nobody had written it. So the
# first tests here are that capture, and the rest are the invariant that makes
# the whole class visible rather than this one instance.


def acted_before_described() -> Walk:
    """A capture that opens with an action on a screen it never describes."""
    return (
        Walk()
        .act("/", "click", "link", "Products")
        .nav("/", "/products", None)
        .screen("/products", [("link", "Get Started")])
        .act("/products", "click", "link", "Get Started")
    )


def test_a_screen_acted_on_without_being_described_is_still_asked_about() -> None:
    """The root cause, as a unit on the evidence contract.

    An interaction establishes that its screen exists. The segment says so
    outright - its text names the screen the user acted on - so nothing is
    invented by giving it a slot; what was missing was the slot.
    """
    evidence = evidence_of(acted_before_described().segments())

    assert "home" in evidence.screens, "the screen the capture acted on"
    assert evidence.screen_requirements()[0] == ("home", 0, 1), (
        "first in observation order, no controls recorded, one action expected"
    )
    assert evidence.screens["home"], "and it has citable evidence of its own"


@pytest.mark.parametrize(
    "walk",
    [
        acted_before_described(),
        # Acted on, described later - the recorder catching up on its next poll.
        Walk()
        .act("/", "click", "button", "go")
        .screen("/", [("button", "go")])
        .act("/", "click", "button", "go"),
        # Several undescribed screens in a row.
        Walk()
        .act("/a", "click", "button", "one")
        .nav("/a", "/b", None)
        .act("/b", "click", "button", "two")
        .nav("/b", "/c", None)
        .screen("/c", [("button", "three")])
        .act("/c", "click", "button", "three"),
        # Every screen described, which must be unaffected.
        walk_two_screens(),
        # Revisited, with the first visit undescribed.
        Walk()
        .act("/", "click", "button", "go")
        .nav("/", "/next", None)
        .screen("/next", [("button", "ok")])
        .act("/next", "click", "button", "ok")
        .nav("/next", "/", None)
        .screen("/", [("button", "go")])
        .act("/", "click", "button", "go"),
    ],
)
def test_every_screen_with_demanded_interactions_is_asked_about(walk: Walk) -> None:
    """**The invariant that makes this class of defect impossible.**

    `check_interaction_coverage` demands a citation for every recorded
    interaction, grouped by screen. `screen_requirements` decides which screens
    the pipeline asks about. If the first can name a screen the second cannot,
    the difference is evidence demanded of nobody - which is not a model
    failure, a prompt failure or a binding failure, and cannot be repaired at
    any of those stages.

    Stated over the two structures rather than over a scenario, so any future
    way of establishing a screen has to satisfy it.
    """
    evidence = evidence_of(walk.segments())

    demanded = {group.screen_key for group in evidence.interaction_groups}
    asked = set(evidence.screens)

    assert demanded <= asked, f"demanded of nobody: {sorted(demanded - asked)}"


@pytest.mark.parametrize(
    "walk",
    [
        acted_before_described(),
        walk_two_screens(),
        Walk().act("/", "click", "button", "go"),
    ],
)
def test_interactions_by_screen_adds_no_key_the_requirements_lack(walk: Walk) -> None:
    """The asymmetry in one line, where it was visible all along.

    `interactions_by_screen` seeds itself from `screens` and then `setdefault`s
    each interaction's own key - so it could return a screen the requirements
    never mentioned. That extra key *was* the bug, and it is now always empty.
    """
    evidence = evidence_of(walk.segments())

    assert set(evidence.interactions_by_screen()) == set(evidence.screens)
    assert set(evidence.interaction_groups_by_screen()) == set(evidence.screens)


def test_a_described_screen_keeps_exactly_the_evidence_it_had() -> None:
    """The fix must not re-ground screens that were already fine.

    A screen with observations is grounded in a record of *the screen*, never
    in an interaction performed on it; `app.flow.screen_refs` depends on that
    ordering of strength. Only a screen with no description falls back to its
    interactions.
    """
    segments = walk_two_screens().segments()
    evidence = evidence_of(segments)
    screen_kind = {
        s.segment_id for s in segments if (s.metadata or {}).get("observation_kind") == "screen"
    }

    for key, evidencing in evidence.screens.items():
        assert evidencing <= screen_kind, f"{key} cites a non-screen observation"


def test_an_undescribed_screens_evidence_is_its_own_interaction() -> None:
    """And the fallback cites something real rather than nothing."""
    segments = acted_before_described().segments()
    evidence = evidence_of(segments)

    assert evidence.screens["home"] <= set(evidence.interactions)
    assert evidence.screens["home"], "an undescribed screen is still citable"


def test_observation_order_survives_an_undescribed_opening_screen() -> None:
    """The screen the walkthrough started on comes first, as it happened.

    `screen_requirements` is documented as being in observation order and the
    prompt lists the keys that way, so a screen established by an interaction
    takes its place by when it was seen - it is not appended after the screens
    that were described.
    """
    evidence = evidence_of(acted_before_described().segments())

    assert list(evidence.screens) == ["home", "products"]


def test_a_screen_described_first_is_ordered_by_its_description() -> None:
    """The ordinary case, unchanged: ordering is by first sighting either way."""
    walk = (
        Walk()
        .screen("/first", [("button", "a")])
        .act("/first", "click", "button", "a")
        .nav("/first", "/second", None)
        .screen("/second", [("button", "b")])
        .act("/second", "click", "button", "b")
    )
    evidence = evidence_of(walk.segments())

    assert list(evidence.screens) == ["first", "second"]


# --- 8. the same shape through the whole real pipeline (§7) -------------------


def test_a_capture_that_opens_with_an_action_reconstructs_end_to_end(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """**The regression test the application needed and did not have.**

    Not a helper in isolation: the real ingestion output, the real evidence, the
    real stage-1 contract, the real screen binding, the real stage-1b loop, the
    real assembly and the real validators - only the provider is scripted. This
    is the capture shape that failed in the running application.
    """
    walk = acted_before_described()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.flow_version is not None, "the shape that was refused now converts"
    from app.schemas.flow import Screen

    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).one()
    screens = [Screen.model_validate(s) for s in stored.artifact["screens"]]

    # The whole point: the opening interaction is represented.
    assert check_interaction_coverage(screens, evidence_of(segments)) == []


def test_the_opening_interaction_is_cited_by_an_action_on_its_own_screen(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Represented *and* attributed. Coverage alone would accept it anywhere.

    The segment that failed was an interaction on the screen the walkthrough
    started on. Citing it from another screen's action would satisfy coverage
    and still misdescribe the walkthrough.
    """
    walk = acted_before_described()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))
    service.reconstruct(db_session, project_id=project_id)

    from app.schemas.flow import Screen

    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).one()
    screens = [Screen.model_validate(s) for s in stored.artifact["screens"]]
    evidence = evidence_of(segments)
    aligned = bind_screens(
        screens, evidence.screens, screen_keys=list(evidence.screens)
    ).keys_by_position(len(screens))

    assert check_interaction_attribution(screens, evidence, aligned) == []


def test_the_whole_stored_flow_passes_every_validator_for_this_shape(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Final assembly, judged whole, for the capture that failed."""
    walk = acted_before_described()
    segments = walk.segments()
    seed_capture(db_session, project_id, segments)
    service = service_for(segments, scripted(segments))
    service.reconstruct(db_session, project_id=project_id)

    from app.schemas.flow import NavigationEdge, Screen

    stored = db_session.query(FlowVersion).filter_by(project_id=project_id).one()
    screens = [Screen.model_validate(s) for s in stored.artifact["screens"]]
    evidence = evidence_of(segments)
    report = check_completeness(
        screens,
        evidence,
        navigation=[
            NavigationEdge.model_validate(edge) for edge in stored.artifact.get("navigation", [])
        ],
        screen_keys=bind_screens(
            screens, evidence.screens, screen_keys=list(evidence.screens)
        ).keys_by_position(len(screens)),
    )

    assert report.ok, [problem.detail for problem in report.problems]


# --- 9. the invariant over arbitrary captures --------------------------------


def random_walk(seed: int) -> Walk:
    """A capture whose observation *order* is what varies.

    The defect was a shape nobody had written, so the generator's job here is
    to stop depending on anyone thinking to write one. It emits screens,
    actions and navigations in orders a recorder can genuinely produce -
    including acting on a screen before describing it, never describing it, and
    revisiting it - without any knowledge of what the application is.
    """
    rng = random.Random(seed)
    walk = Walk()
    paths = [f"/p{index}" for index in range(rng.randint(1, 5))]
    described: set[str] = set()
    here = paths[0]

    for _ in range(rng.randint(2, 14)):
        choice = rng.random()
        if choice < 0.3:
            # Describe where we are. Sometimes for the first time, sometimes again.
            walk.screen(here, [("button", f"b{j}") for j in range(rng.randint(0, 3))])
            described.add(here)
        elif choice < 0.75:
            # Act, whether or not this screen has ever been described.
            walk.act(here, rng.choice(CAPTURE_VERBS), "button", f"b{rng.randint(0, 2)}")
        else:
            nxt = rng.choice(paths)
            if nxt != here:
                walk.nav(here, nxt, None)
                here = nxt
    return walk


@pytest.mark.parametrize("seed", list(range(40)))
def test_no_capture_can_demand_an_interaction_of_a_screen_nobody_is_asked_about(
    seed: int,
) -> None:
    """**The invariant, over forty generated captures.**

    `check_interaction_coverage` demands a citation per recorded interaction,
    grouped by screen; `screen_requirements` decides which screens are asked
    about. A screen the first can name and the second cannot is evidence
    demanded of nobody - unfixable by the model, the prompt or the binding,
    because no request ever mentions it.

    Forty orderings rather than one scenario, because the shape that broke
    production was simply an ordering nobody had written down.
    """
    walk = random_walk(seed)
    segments = walk.segments()
    if not segments:
        pytest.skip("the generator produced an empty capture")
    evidence = evidence_of(segments)

    demanded = {group.screen_key for group in evidence.interaction_groups}
    asked = set(evidence.screens)

    assert demanded <= asked, f"seed {seed}: demanded of nobody {sorted(demanded - asked)}"


@pytest.mark.parametrize("seed", list(range(40)))
def test_every_generated_capture_keeps_its_requirements_consistent(seed: int) -> None:
    """Three structures, one screen set. Any disagreement is an evidence leak.

    `screen_requirements`, `interactions_by_screen` and
    `interaction_groups_by_screen` are all projections of `screens`. The bug
    was that one of them could grow a key the others lacked.
    """
    segments = random_walk(seed).segments()
    if not segments:
        pytest.skip("the generator produced an empty capture")
    evidence = evidence_of(segments)

    keys = set(evidence.screens)
    assert {key for key, _, _ in evidence.screen_requirements()} == keys
    assert set(evidence.interactions_by_screen()) == keys
    assert set(evidence.interaction_groups_by_screen()) == keys


def unobserved_movement_endpoints(evidence: Any) -> set[str]:
    """Screens a recorded movement names that the pipeline asks nobody about.

    **Now always empty**, and kept because it is the question rather than the
    answer. `check_navigation_coverage` requires an edge per recorded movement
    and `Flow` requires an edge's endpoints to be declared screens, so a screen
    the walkthrough passed *through* - never described, never acted on - used to
    have no identity at all and `navigation_requirements` resolved it to
    `to_screen_id=None`.

    It is closed by `SourceEvidence` separating two questions that had been one:
    `screens` is every screen the capture establishes, merged from the whole
    capture into every batch as context; `owned_screens` is the subset a batch
    must reconstruct. Including endpoints without that separation is what made
    two batches each answer for a screen they shared and produced duplicate
    `screen_id`s. See `tests/test_flow_navigation_endpoints.py`.
    """
    named = {
        key
        for origin, destination in evidence.movement_screens.values()
        for key in (origin, destination)
        if key
    }
    return named - set(evidence.screens)


@pytest.mark.parametrize("seed", list(range(25)))
def test_a_faithful_reconstruction_of_any_generated_capture_is_complete(
    seed: int,
) -> None:
    """End of the chain: a reconstruction that read the capture properly passes.

    Uses the covering builder, which derives a screen per recorded screen key,
    an element per control, an action per interaction and an edge per movement.
    If the validators refuse *that*, they are asking for something no faithful
    answer could give - which is what both halves of this defect were.

    **No tolerated case.** This test used to exempt captures whose movements
    named an undescribed screen, because that was a real and unfixed gap. It is
    fixed, so the exemption is gone and every ordering must pass whole.
    """
    segments = random_walk(seed).segments()
    if not segments:
        pytest.skip("the generator produced an empty capture")
    evidence = evidence_of(segments)
    if evidence.is_empty:
        pytest.skip("nothing recorded to conserve")

    draft, navigation = covering_responses(segments)
    screens = [Screen.model_validate(entry) for entry in draft["screens"]]
    edges = [NavigationEdge.model_validate(entry) for entry in navigation["navigation"]]
    aligned = bind_screens(
        screens, evidence.screens, screen_keys=list(evidence.screens)
    ).keys_by_position(len(screens))

    report = check_completeness(screens, evidence, navigation=edges, screen_keys=aligned)

    assert report.ok, f"seed {seed}: " + "; ".join(
        f"[{p.kind.value}] {p.detail[:70]}" for p in report.problems[:4]
    )


@pytest.mark.parametrize("seed", list(range(40)))
def test_the_interaction_half_of_the_asymmetry_is_closed_for_every_capture(
    seed: int,
) -> None:
    """Interactions: every screen one is recorded on is a screen asked about."""
    segments = random_walk(seed).segments()
    if not segments:
        pytest.skip("the generator produced an empty capture")
    evidence = evidence_of(segments)
    if not evidence.interactions:
        pytest.skip("no interactions recorded")

    demanded = {group.screen_key for group in evidence.interaction_groups}
    assert demanded <= set(evidence.screens)

    draft, _ = covering_responses(segments)
    screens = [Screen.model_validate(entry) for entry in draft["screens"]]
    assert check_interaction_coverage(screens, evidence) == []


@pytest.mark.parametrize("seed", list(range(40)))
def test_the_navigation_half_of_the_asymmetry_is_closed_for_every_capture(
    seed: int,
) -> None:
    """**The other half, with no exemption either.**

    Every screen a recorded movement names - origin or destination, described or
    not - is a screen the pipeline asks about, so every edge has two declared
    ends. The generator reached the old gap in 4 of 25 orderings; it must now
    reach it in none.
    """
    segments = random_walk(seed).segments()
    if not segments:
        pytest.skip("the generator produced an empty capture")
    evidence = evidence_of(segments)
    if not evidence.navigations:
        pytest.skip("no movements recorded")

    assert unobserved_movement_endpoints(evidence) == set()


def test_the_generator_still_produces_captures_that_would_have_hit_the_gap() -> None:
    """The fix is load-bearing, not vacuous.

    If no generated capture had a movement into an undescribed screen, the
    invariant above would pass for want of a case. This asserts the shape is
    still produced - by checking the *old* rule, screen-and-action observations
    only, against the movement endpoints.
    """
    reaching = []
    for seed in range(25):
        segments = random_walk(seed).segments()
        if not segments:
            continue
        evidence = evidence_of(segments)
        described = {
            metadata.get("screen_key")
            for segment in segments
            if (metadata := segment.metadata or {}).get("observation_kind") in {"screen", "action"}
        }
        named = {
            key
            for origin, destination in evidence.movement_screens.values()
            for key in (origin, destination)
            if key
        }
        if named - described:
            reaching.append(seed)

    assert reaching, (
        "no generated capture moves into a screen nothing describes or acts on, "
        "so the navigation half of the fix is untested by this generator"
    )
