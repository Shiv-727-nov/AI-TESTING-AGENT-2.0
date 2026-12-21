"""Finishing a truncated answer in parts, and refusing to pretend it finished.

`app.flow.continuation` turns a `MAX_TOKENS` failure into the first part of a
multi-part answer. The risk it carries is obvious and is what most of this file
is about: a mechanism that assembles an artifact from several responses can very
easily produce something that *looks* whole. So the tests are weighted towards
the negative properties.

**The four that matter most**, each pinned by name:

* `test_the_merged_result_faces_the_whole_contract` — the combined artifact goes
  through the real response model, so a short collection fails exactly where a
  short single-call answer would.
* `test_a_part_that_adds_nothing_ends_the_continuation` — the progress bound.
  There is no part limit, so this is what makes the loop total.
* `test_completed_items_are_never_asked_for_twice` and
  `test_a_part_that_resends_completed_work_does_not_duplicate_it` — the two
  halves of "do not repeat completed work": the prompt excludes them, and the
  accumulator discards them even if the model ignores that.
* `test_an_item_that_fails_its_own_contract_is_not_kept` — partial items are
  rejected, not half-accepted.

Everything is driven through a scripted callback, so **no provider is
constructed and nothing is sent**. The models are the real ones where the point
is the real contract (`app.flow.staged.FlowDraft`, `ScreenActions`) and small
local ones where the point is the mechanism.

The integration tests — continuation driven through the real `_run_stage`
against a scripted `FakeProvider` — live in `test_flow_staged.py`, beside the
seeded walkthrough project and the stage-1 response helpers they need.
"""

from __future__ import annotations

import itertools
import json
from typing import Any

import pytest
from pydantic import BaseModel, Field, ValidationError

from app.core.errors import LLMError
from app.flow.continuation import (
    CONTINUATION_DETAIL_KEY,
    ENVELOPE_VERSION,
    CollectionSpec,
    ContinuationContract,
    ContinuationOutcome,
    ContinuationPart,
    ContinuationState,
    IncompleteOutput,
    continuation_fingerprint,
    continuation_part_model,
    merge,
    run_with_continuation,
)
from app.flow.prompt import FlowPrompt, build_continuation_prompt
from app.flow.service import CONTINUABLE_STAGES, STAGE1_PURPOSE, STAGE1B_PURPOSE
from app.flow.staged import ScreenActions
from app.llm.base import LLMUsage

# --- a small model, where the mechanism is the point --------------------------


class Thing(BaseModel):
    thing_id: str
    label: str


class Bag(BaseModel):
    title: str = "a bag"
    things: list[Thing] = Field(min_length=4)
    notes: list[str] = Field(default_factory=list)


CONTRACT = ContinuationContract(
    collection="things",
    identity_fields=("thing_id",),
    item_label="thing",
    secondary_collections=("notes",),
)
THINGS = [{"thing_id": f"t-{index}", "label": f"Thing {index}"} for index in range(4)]
WHOLE = {"title": "a bag", "things": THINGS, "notes": ["n1"]}


def truncated(payload: dict[str, Any], keep: int, **usage: int) -> LLMError:
    """A real `MAX_TOKENS` failure: the text is a genuine truncated dump.

    Built by cutting an actual serialization rather than by hand, so the
    extraction under test faces the shape a provider really produces.
    """
    return LLMError(
        "provider response hit max_tokens before completing the output",
        details={
            "stop_reason": "MAX_TOKENS",
            "usage": {
                "input_tokens": usage.get("input_tokens", 100),
                "output_tokens": usage.get("output_tokens", 200),
            },
        },
        raw_output=json.dumps(payload)[:keep],
    )


def answered(model: type[BaseModel], body: dict[str, Any], **usage: int) -> Any:
    from app.llm.base import LLMResult

    return LLMResult(
        parsed=model.model_validate(body),
        provider="fake",
        model="fake-1",
        usage=LLMUsage(
            input_tokens=usage.get("input_tokens", 100),
            output_tokens=usage.get("output_tokens", 200),
        ),
        stop_reason="STOP",
    )


def script(*answers: Any):
    """A callback returning each answer in turn, raising the exceptions.

    Records what it was told, which is how the exclusion-list tests assert on
    what the next request would have carried.
    """
    log: list[dict[str, Any]] = []

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        log.append(
            {
                "part": index,
                "schema": schema.__name__,
                "told": list(state.identities),
            }
        )
        answer = answers[index]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    call.log = log  # type: ignore[attr-defined]
    return call


def remainder(schema: type[BaseModel], state: ContinuationState) -> Any:
    """What an honest model returns: the things not yet accepted."""
    missing = [t for t in THINGS if t["thing_id"] not in state.identities]
    return answered(schema, {"things": missing})


# --- 1. the common path is untouched ------------------------------------------


def test_an_answer_that_fits_is_one_call_and_is_not_continued() -> None:
    """The overwhelmingly common case adds one branch and no behaviour."""
    call = script(answered(Bag, WHOLE))

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert isinstance(outcome, ContinuationOutcome)
    assert outcome.parts_used == 1
    assert outcome.continued is False
    assert [t.thing_id for t in outcome.merged.things] == [t["thing_id"] for t in THINGS]
    assert call.log[0]["schema"] == "Bag", "the first part uses the real schema"


# --- 2. continuing ------------------------------------------------------------


@pytest.mark.parametrize("keep", [90, 120, 150, 180, 210])
def test_a_truncated_answer_is_finished_in_parts(keep: int) -> None:
    """Cut anywhere, and the answer still completes with every item once."""
    answers: list[Any] = [truncated(WHOLE, keep)]

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index < len(answers):
            raise answers[index]
        return remainder(schema, state)

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert [t.thing_id for t in outcome.merged.things] == [t["thing_id"] for t in THINGS]
    assert outcome.continued is True


@pytest.mark.parametrize("truncations", [1, 2, 3])
def test_several_truncations_in_a_row_still_complete(truncations: int) -> None:
    """There is no part limit, so repeated truncation is survivable."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        missing = [t for t in THINGS if t["thing_id"] not in state.identities]
        if index < truncations:
            raise truncated({"title": "a bag", "things": missing}, 75)
        return answered(schema, {"things": missing})

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert [t.thing_id for t in outcome.merged.things] == [t["thing_id"] for t in THINGS]
    assert outcome.parts_used == truncations + 1


def test_completed_items_are_never_asked_for_twice() -> None:
    """Each part is told exactly what is already held, and asked only for the rest."""
    told: list[list[str]] = []

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        told.append(list(state.identities))
        missing = [t for t in THINGS if t["thing_id"] not in state.identities]
        if index < 2:
            # Each truncated part gets through exactly one more item.
            raise truncated({"title": "a bag", "things": missing}, 75)
        return answered(schema, {"things": missing})

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert told[0] == [], "the first part is told nothing"
    assert len(told) == 3
    for earlier, later in itertools.pairwise(told):
        assert earlier == later[: len(earlier)], "the exclusion list only grows"
        assert len(later) > len(earlier), "and grows by what the last part added"
    assert [t.thing_id for t in outcome.merged.things] == [t["thing_id"] for t in THINGS]


def test_a_continuation_part_is_asked_against_the_collection_alone() -> None:
    """A part may legitimately return two of four, so it cannot carry the minimum.

    `Bag.things` requires four. A continuation that returned two against that
    model would be refused on arrival for being a correct answer to the
    question it was asked.
    """
    seen: list[str] = []

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        seen.append(schema.__name__)
        if index == 0:
            raise truncated(WHOLE, 90)
        return remainder(schema, state)

    run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert seen == ["Bag", "ContinuedBag"]

    part_model = continuation_part_model(Bag, CONTRACT)
    assert set(part_model.model_fields) == {"things", "notes"}
    assert len(part_model.model_validate({"things": THINGS[:1]}).things) == 1
    assert len(part_model.model_validate({"things": []}).things) == 0
    with pytest.raises(ValidationError):
        part_model.model_validate({"things": [], "unexpected": 1})


def test_the_scalars_a_truncated_part_wrote_are_not_asked_for_again() -> None:
    """A field written before the cut is kept, so the merge can satisfy it."""
    state = ContinuationState(contract=CONTRACT)

    def call(schema: type[BaseModel], index: int, working: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 90)
        return remainder(schema, working)

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call, state=state)

    assert state.carried.get("title") == "a bag"
    assert outcome.merged.title == "a bag"


def test_the_usage_of_every_part_is_reported_not_only_the_last() -> None:
    """A truncated part was generated and billed; under-reporting hides the cost."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 90, input_tokens=1000, output_tokens=4000)
        return remainder(schema, state)

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert outcome.result.usage.output_tokens == 4000 + 200
    assert outcome.result.usage.input_tokens == 1000 + 100


# --- 3. what must never happen ------------------------------------------------


def test_the_merged_result_faces_the_whole_contract() -> None:
    """Three of four is not four, and nothing here makes it so."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 90)
        return answered(schema, {"things": [THINGS[2]]})

    with pytest.raises(ValidationError, match="at least 4"):
        run_with_continuation(schema=Bag, contract=CONTRACT, call=call)


def test_a_part_that_adds_nothing_ends_the_continuation() -> None:
    """The progress bound, which is what makes an unbounded loop total."""
    call = script(truncated(WHOLE, 90), truncated({"title": "a bag", "things": THINGS[:1]}, 90))

    with pytest.raises(IncompleteOutput) as caught:
        run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert caught.value.details["continuation_outcome"] == "stalled"
    metrics = caught.value.details[CONTINUATION_DETAIL_KEY]
    assert metrics["accepted"] >= 1, "what did arrive is preserved, not discarded"
    assert caught.value.state.accepted_count == metrics["accepted"]


def test_a_part_that_resends_completed_work_does_not_duplicate_it() -> None:
    """The accumulator does not trust the instruction to have been followed."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 90)
        return answered(schema, {"things": THINGS})  # every one, again

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    identities = [t.thing_id for t in outcome.merged.things]
    assert identities == [t["thing_id"] for t in THINGS]
    assert len(identities) == len(set(identities))
    assert outcome.state.to_metrics()["duplicates_discarded"] >= 1


def test_two_parts_that_disagree_about_one_item_do_not_merge() -> None:
    """Last-write-wins would replace a validated item with a revised one."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 90)
        clash = {"thing_id": THINGS[0]["thing_id"], "label": "RENAMED"}
        return answered(schema, {"things": [clash, *THINGS[1:]]})

    with pytest.raises(IncompleteOutput) as caught:
        run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert caught.value.details["continuation_outcome"] == "conflicted"
    conflicts = caught.value.details[CONTINUATION_DETAIL_KEY]["conflicts"]
    assert conflicts[0]["kind"] == "divergent_item"
    assert conflicts[0]["identity"] == THINGS[0]["thing_id"]


def test_two_parts_that_disagree_about_a_scalar_do_not_merge() -> None:
    """The parts are answers to one question, so one field cannot have two values."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 90)
        return answered(Bag.model_construct, {})  # unused

    state = ContinuationState(contract=ContinuationContract("things", ("thing_id",)))
    from app.flow.continuation import _carry

    _carry(state, {"title": "first"}, index=0)
    _carry(state, {"title": "second"}, index=1)

    assert state.conflicts
    assert state.conflicts[0]["kind"] == "divergent_field"
    assert state.conflicts[0]["field"] == "title"


def test_an_item_that_fails_its_own_contract_is_not_kept() -> None:
    """Half an item is not an item, and is recorded rather than dropped."""
    broken = {"title": "a bag", "things": [THINGS[0], {"thing_id": "t-9"}, THINGS[1]]}
    call = script(
        truncated(broken, len(json.dumps(broken)) - 3),
        truncated({"title": "a bag", "things": []}, 30),
    )

    with pytest.raises(IncompleteOutput) as caught:
        run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    accepted = caught.value.state.identities
    assert "t-9" not in accepted, "an item missing `label` was refused"
    rejected = caught.value.state.parts[0].rejected
    assert rejected and rejected[0]["problems"][0]["type"] == "missing"


def test_an_item_with_no_identity_is_refused_rather_than_re_asked() -> None:
    """An item that cannot be named cannot be excluded from the next request."""
    contract = ContinuationContract("things", ("thing_id",), item_label="thing")
    state = ContinuationState(contract=contract)
    from app.flow.continuation import _absorb

    part = _absorb(
        state,
        [{"label": "no id here"}],
        index=0,
        stop_reason="MAX_TOKENS",
        text_length=10,
        item_model=None,
    )

    assert state.accepted_count == 0
    assert part.rejected[0]["problems"][0]["type"] == "identity_missing"


@pytest.mark.parametrize(
    "details",
    [
        {"status_code": 429, "status": "RESOURCE_EXHAUSTED"},
        {"stop_reason": "SAFETY"},
        {"stop_reason": "STOP", "output_problems": [{"loc": "things"}]},
        {"code": "budget_exceeded"},
    ],
)
def test_a_failure_that_is_not_a_truncation_propagates_untouched(
    details: dict[str, Any],
) -> None:
    """A rate limit, a refusal, bad output and a budget stop are not this problem."""
    call = script(LLMError("something else", details=details))

    with pytest.raises(LLMError) as caught:
        run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert not isinstance(caught.value, IncompleteOutput)
    assert caught.value.message == "something else"


def test_a_truncation_carrying_no_text_is_not_continued() -> None:
    """There is nothing to continue from, so it is the plain failure it was."""
    call = script(LLMError("max tokens", details={"stop_reason": "MAX_TOKENS"}))

    with pytest.raises(LLMError) as caught:
        run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert not isinstance(caught.value, IncompleteOutput)


def test_the_failure_carries_no_model_authored_text() -> None:
    """`IncompleteOutput.details` reaches a stored `error_details`."""
    marker = "marker-6d2f91"
    payload = {"title": "a bag", "things": [{"thing_id": "t-0", "label": marker}]}
    call = script(
        truncated(payload, len(json.dumps(payload)) - 2),
        truncated({"title": "a bag", "things": []}, 30),
    )

    with pytest.raises(IncompleteOutput) as caught:
        run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert marker not in json.dumps(caught.value.details)
    assert marker not in json.dumps(caught.value.to_dict())


# --- 4. the secondary collections ---------------------------------------------


def test_a_secondary_collection_is_unioned_across_parts() -> None:
    """A later part's notes belong to the items it contributed."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 90)
        missing = [t for t in THINGS if t["thing_id"] not in state.identities]
        return answered(schema, {"things": missing, "notes": ["n2", "n3"]})

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert set(outcome.merged.notes) >= {"n2", "n3"}


def test_a_secondary_entry_repeated_across_parts_is_not_doubled() -> None:
    """A flow-level rule restated in a later part must not become two rules."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 120)
        missing = [t for t in THINGS if t["thing_id"] not in state.identities]
        return answered(schema, {"things": missing, "notes": ["n1"]})

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call)

    assert outcome.merged.notes.count("n1") == 1


# --- 5. durability and recovery ----------------------------------------------


def test_the_envelope_round_trips_through_json() -> None:
    """It is stored in a JSONB column, so it has to survive that exactly."""
    state = ContinuationState(contract=CONTRACT)

    def call(schema: type[BaseModel], index: int, working: ContinuationState) -> Any:
        if index == 0:
            raise truncated(WHOLE, 120)
        raise truncated({"title": "a bag", "things": THINGS[:2]}, 120)

    with pytest.raises(IncompleteOutput):
        run_with_continuation(schema=Bag, contract=CONTRACT, call=call, state=state)

    envelope = json.loads(json.dumps(state.to_envelope()))
    restored = ContinuationState.from_envelope(envelope, CONTRACT)

    assert restored is not None
    assert restored.items == state.items
    assert restored.identities == state.identities
    assert [p.index for p in restored.parts] == [p.index for p in state.parts]
    assert restored.carried == state.carried
    assert restored.secondary == state.secondary


def test_an_interrupted_continuation_resumes_from_its_checkpoint() -> None:
    """The point of persisting at all: the second run does not redo the first's work."""
    first = ContinuationState(contract=CONTRACT)
    with pytest.raises(IncompleteOutput):
        run_with_continuation(
            schema=Bag,
            contract=CONTRACT,
            call=script(
                truncated(WHOLE, 120),
                truncated({"title": "a bag", "things": THINGS[:2]}, 120),
            ),
            state=first,
        )
    already = list(first.identities)
    assert already, "the interrupted run accepted something"

    resumed = ContinuationState.from_envelope(json.loads(json.dumps(first.to_envelope())), CONTRACT)
    assert resumed is not None
    seen: list[dict[str, Any]] = []

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        seen.append({"schema": schema.__name__, "told": list(state.identities)})
        return remainder(schema, state)

    outcome = run_with_continuation(schema=Bag, contract=CONTRACT, call=call, state=resumed)

    assert seen[0]["told"] == already, "the resumed call excludes the kept items"
    assert seen[0]["schema"] == "ContinuedBag", "it is a continuation, not a restart"
    assert [t.thing_id for t in outcome.merged.things] == [t["thing_id"] for t in THINGS]
    assert outcome.parts_used > len(first.parts), "the history is extended, not replaced"


@pytest.mark.parametrize(
    ("label", "mutate"),
    [
        ("a newer envelope version", lambda e: {**e, "envelope_version": ENVELOPE_VERSION + 1}),
        ("a different collection", lambda e: {**e, "collection": "others"}),
        ("a different identity rule", lambda e: {**e, "identity_fields": ["other_id"]}),
        ("items without identities", lambda e: {**e, "identities": []}),
        ("identities without items", lambda e: {**e, "items": []}),
        ("items that are not a list", lambda e: {**e, "items": "nope"}),
        ("parts recorded out of order", lambda e: {**e, "parts": [{"index": 3}, {"index": 1}]}),
        ("nothing at all", lambda e: None),
    ],
)
def test_an_envelope_that_cannot_be_trusted_is_refused(label: str, mutate: Any) -> None:
    """Continuing an answer to a different question is worse than starting over."""
    state = ContinuationState(contract=CONTRACT)
    state.items.append(THINGS[0])
    state.identities.append(THINGS[0]["thing_id"])
    envelope = state.to_envelope()

    assert ContinuationState.from_envelope(envelope, CONTRACT) is not None, label
    assert ContinuationState.from_envelope(mutate(envelope), CONTRACT) is None, label


def test_the_request_fingerprint_separates_two_questions() -> None:
    """Stored parts belong to one prompt and schema, not to a position."""
    base = continuation_fingerprint("segments-digest", STAGE1_PURPOSE, "9", "")

    assert base == continuation_fingerprint("segments-digest", STAGE1_PURPOSE, "9", "")
    assert base != continuation_fingerprint("segments-digest", STAGE1_PURPOSE, "10", "")
    assert base != continuation_fingerprint("other-digest", STAGE1_PURPOSE, "9", "")
    assert base != continuation_fingerprint("segments-digest", STAGE1B_PURPOSE, "9", "")
    assert len(base) == 64


# --- 6. the prompt ------------------------------------------------------------


def _prompt() -> FlowPrompt:
    return FlowPrompt(
        system="SYSTEM RULES",
        user="SOURCE SEGMENTS\n[seg_aaaaaa_0001] (text, ordinal 0) a line",
        prompt_version=9,
        segment_count=1,
        segment_ids=("seg_aaaaaa_0001",),
    )


def test_the_continuation_prompt_excludes_what_was_accepted() -> None:
    built = build_continuation_prompt(
        _prompt(),
        collection="screens",
        already_returned=["screen-0", "screen-1"],
        item_label="screen",
    )

    assert "DO NOT REPEAT" in built.user
    assert "- screen-0" in built.user
    assert "- screen-1" in built.user
    assert "ONLY the screens that are still missing" in built.user


def test_the_continuation_prompt_keeps_the_catalogue_and_the_rules() -> None:
    """The seam is single-shot: without the catalogue the model cannot cite."""
    original = _prompt()
    built = build_continuation_prompt(
        original, collection="screens", already_returned=["screen-0"], item_label="screen"
    )

    assert original.user in built.user
    assert built.system == original.system
    assert built.prompt_version == original.prompt_version
    assert built.segment_ids == original.segment_ids


def test_the_continuation_prompt_does_not_call_the_answer_rejected() -> None:
    """A repair says "you were wrong"; this says "you were cut off"."""
    built = build_continuation_prompt(
        _prompt(), collection="screens", already_returned=["screen-0"], item_label="screen"
    )

    assert "REJECTED" not in built.user
    assert "Nothing is wrong with them" in built.user
    assert "CUT OFF" in built.user


def test_the_continuation_prompt_states_a_total_only_when_it_is_known() -> None:
    """An invented total is an instruction to pad the answer."""
    without = build_continuation_prompt(
        _prompt(), collection="screens", already_returned=["s0"], item_label="screen"
    )
    assert "expected in total" not in without.user

    with_total = build_continuation_prompt(
        _prompt(),
        collection="screens",
        already_returned=["s0"],
        item_label="screen",
        expected_total=5,
    )
    assert "5 screens are expected in total, so 4 remain." in with_total.user


def test_a_continuation_prompt_with_nothing_accepted_is_a_caller_bug() -> None:
    with pytest.raises(ValueError, match="at least one returned item"):
        build_continuation_prompt(
            _prompt(), collection="screens", already_returned=[], item_label="screen"
        )


# --- 7. the stages that declare themselves continuable ------------------------


def test_every_declared_contract_matches_its_stage_s_real_model() -> None:
    """A contract naming a field its schema does not have would never fire.

    Checked against the actual response models rather than restated here, so a
    renamed field fails this test instead of silently disabling continuation.
    """
    from app.flow.document import DocumentBatchDraft
    from app.flow.staged import FlowDraft

    models = {
        "flow_reconstruction_stage1": FlowDraft,
        "flow_reconstruction_stage1_actions": ScreenActions,
        "flow_reconstruction_document_screens": DocumentBatchDraft,
    }
    assert set(models) == set(CONTINUABLE_STAGES), "a stage was added without a model here"

    for purpose, contract in CONTINUABLE_STAGES.items():
        model = models[purpose]
        assert contract.collection in model.model_fields, purpose
        for name in contract.secondary_collections:
            assert name in model.model_fields, f"{purpose}.{name}"
        part = continuation_part_model(model, contract)
        assert contract.collection in part.model_fields


def test_the_identity_field_is_one_the_source_contract_makes_unique() -> None:
    """An exclusion list is only safe if the identity really identifies."""
    from app.schemas.flow import Action, Screen

    assert CONTINUABLE_STAGES[STAGE1_PURPOSE].identity_fields == ("screen_id",)
    assert "screen_id" in Screen.model_fields
    assert CONTINUABLE_STAGES[STAGE1B_PURPOSE].identity_fields == ("action_id",)
    assert "action_id" in Action.model_fields


def test_stage_two_navigation_is_deliberately_not_continuable() -> None:
    """An edge has no id, so an exclusion list would have to carry whole bodies.

    Pinned so this reads as a decision rather than an omission; a navigation
    answer that does not fit needs a smaller batch, which `_batched_navigation`
    already provides.
    """
    from app.flow.service import DOCUMENT_STAGE2_PURPOSE, STAGE2_PURPOSE

    assert STAGE2_PURPOSE not in CONTINUABLE_STAGES
    assert DOCUMENT_STAGE2_PURPOSE not in CONTINUABLE_STAGES


def test_stage_one_b_continues_the_real_screen_actions_contract() -> None:
    """The YouTube Music stage, end to end on its own model."""
    contract = CONTINUABLE_STAGES[STAGE1B_PURPOSE]
    ref = {"segment_id": "seg_aaaaaa_0001", "confidence": "explicit"}
    actions = [
        {
            "action_id": f"act-{index}",
            "description": f"Click control {index}",
            "source_refs": [ref],
        }
        for index in range(5)
    ]
    whole = {"actions": actions}

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        missing = [a for a in actions if a["action_id"] not in state.identities]
        if index == 0:
            raise truncated(whole, 150)
        return answered(schema, {"actions": missing})

    outcome = run_with_continuation(schema=ScreenActions, contract=contract, call=call)

    assert isinstance(outcome.merged, ScreenActions)
    assert [a.action_id for a in outcome.merged.actions] == [a["action_id"] for a in actions]
    assert outcome.continued is True


def test_merge_preserves_source_refs_and_arrival_order() -> None:
    """Traceability and order are what the stages downstream depend on."""
    contract = CONTINUABLE_STAGES[STAGE1B_PURPOSE]
    state = ContinuationState(contract=contract)
    for index, segment in enumerate(("seg_aaaaaa_0003", "seg_aaaaaa_0001")):
        state.items.append(
            {
                "action_id": f"act-{index}",
                "description": f"Do {index}",
                "source_refs": [
                    {
                        "segment_id": segment,
                        "confidence": "inferred",
                        "inference_reason": "it follows from the step",
                    }
                ],
            }
        )
        state.identities.append(f"act-{index}")

    merged = merge(state, ScreenActions)

    assert [a.action_id for a in merged.actions] == ["act-0", "act-1"]
    assert [a.source_refs[0].segment_id for a in merged.actions] == [
        "seg_aaaaaa_0003",
        "seg_aaaaaa_0001",
    ], "arrival order is kept and nothing re-sorts it"
    assert [a.source_refs[0].confidence.value for a in merged.actions] == [
        "inferred",
        "inferred",
    ], "observed-versus-inferred provenance survives the merge"
    assert merged.actions[0].source_refs[0].inference_reason is not None


# --- 8. how a stopped continuation is classified and reported ------------------


def _stalled_failure() -> IncompleteOutput:
    contract = ContinuationContract("screens", ("screen_id",), item_label="screen")
    state = ContinuationState(contract=contract)
    state.items.append({"screen_id": "login", "name": "Login"})
    state.identities.append("login")
    state.parts.append(
        ContinuationPart(
            index=0,
            stop_reason="MAX_TOKENS",
            accepted=("login",),
            text_length=400,
            input_tokens=900,
            output_tokens=16000,
        )
    )
    return IncompleteOutput(
        "the provider ran out of room",
        state=state,
        details={"stop_reason": "MAX_TOKENS", "continuation_outcome": "stalled"},
    )


def test_a_stopped_continuation_classifies_as_a_truncation_that_was_billed() -> None:
    """It is the existing vocabulary, not a sixth failure reason.

    `IncompleteOutput` subclasses `LLMError` so every handler already in place
    applies to it — and the classification that matters is that the output was
    *billed*: a continuation that stopped paid for every part it made.
    """
    from app.flow.failures import OUTPUT_TRUNCATED, classify_failure, failure_details

    exc = _stalled_failure()

    assert isinstance(exc, LLMError)
    assert classify_failure(exc) == OUTPUT_TRUNCATED
    assert failure_details(exc)["billed"] is True


def test_a_stopped_continuation_is_neither_retryable_nor_repairable() -> None:
    """Re-asking buys the same truncation; a repair re-asks.

    This is the one judgement that decides whether the stage ends or spends
    another call, so it is pinned rather than left to the base class.
    """
    from app.diagnostics import FailureKind, diagnose

    diagnostic = diagnose(_stalled_failure())

    assert diagnostic.kind is FailureKind.TRUNCATED_OUTPUT
    assert diagnostic.retryable is False
    assert diagnostic.repairable is False


def test_the_api_payload_says_how_far_the_continuation_got() -> None:
    """Flat counts survive the sanitizer; the nested history does not go there."""
    from app.diagnostics import diagnose

    payload = diagnose(_stalled_failure()).to_ui_payload()
    evidence = payload.get("evidence", payload)

    assert evidence["continuation_parts"] == 1
    assert evidence["continuation_accepted"] == 1
    assert evidence["continuation_collection"] == "screens"
    assert evidence["continuation_outcome"] == "stalled"


def test_the_stored_diagnostic_keeps_the_per_part_history() -> None:
    """`_record_chunk_failure` writes `details` straight to JSONB, so it is there.

    Counts, identities and token figures — the things a forensic reader needs
    to tell "almost finished" from "stopped at the start" — and no item body.
    """
    exc = _stalled_failure()

    stored = exc.details[CONTINUATION_DETAIL_KEY]
    assert stored["accepted"] == 1
    assert stored["accepted_identities"] == ["login"]
    assert stored["part_detail"][0]["output_tokens"] == 16000
    assert stored["part_detail"][0]["stop_reason"] == "MAX_TOKENS"
    assert "Login" not in json.dumps(stored), "an item's body is not a diagnostic"


def test_every_flat_continuation_key_is_allowlisted() -> None:
    """A key the sanitizer drops is a key the failure page cannot show.

    Asserted against the allowlist itself rather than restated, so adding a
    counter without allowlisting it fails here instead of going silently
    missing in production.
    """
    from app.diagnostics import _SAFE_EVIDENCE_KEYS

    flat = {
        key
        for key in _stalled_failure().details
        if key.startswith("continuation") and key != CONTINUATION_DETAIL_KEY
    }

    assert flat, "there are flat keys to check"
    assert flat <= _SAFE_EVIDENCE_KEYS, sorted(flat - _SAFE_EVIDENCE_KEYS)
    assert CONTINUATION_DETAIL_KEY not in _SAFE_EVIDENCE_KEYS, "the nested one stays out"


# --- 9. several identified collections in one answer ---------------------------
#
# A test suite answers with `qa` **and** `developer`, both keyed by `test_id`,
# and neither subordinate to the other. `also` is what makes that work;
# treating `developer` as a `secondary_collection` would union it by value,
# which silently accepts a revised case under an id already held.


class Case(BaseModel):
    test_id: str
    title: str


class Suite(BaseModel):
    schema_version: int = 1
    qa: list[Case] = Field(min_length=2)
    developer: list[Case] = Field(min_length=2)


SUITE_CONTRACT = ContinuationContract(
    collection="qa",
    identity_fields=("test_id",),
    item_label="test case",
    also=(CollectionSpec("developer", ("test_id",), "developer case"),),
)
QA = [{"test_id": f"QA-00{i}", "title": f"QA case {i}"} for i in (1, 2, 3)]
DEV = [{"test_id": f"UT-00{i}", "title": f"Unit case {i}"} for i in (1, 2)]
SUITE = {"schema_version": 1, "qa": QA, "developer": DEV}


def suite_remainder(schema: type[BaseModel], state: ContinuationState) -> Any:
    held = set(state.all_identities())
    return answered(
        schema,
        {
            "qa": [c for c in QA if c["test_id"] not in held],
            "developer": [c for c in DEV if c["test_id"] not in held],
        },
    )


def test_both_case_lists_are_continued_and_merged() -> None:
    """One part may add to either list, and the merged suite holds both whole."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(SUITE, 150)
        return suite_remainder(schema, state)

    outcome = run_with_continuation(schema=Suite, contract=SUITE_CONTRACT, call=call)

    assert [c.test_id for c in outcome.merged.qa] == [c["test_id"] for c in QA]
    assert [c.test_id for c in outcome.merged.developer] == [c["test_id"] for c in DEV]
    assert outcome.continued is True


def test_a_truncation_inside_the_second_list_keeps_the_first_one_whole() -> None:
    """The case `also` exists for: `qa` finished, `developer` was cut.

    Asking for `qa` again would pay for every case in it a second time.
    """
    text = json.dumps(SUITE)
    keep = text.index("UT-002")
    told: list[dict[str, list[str]]] = []

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        told.append({s.name: list(state.bucket(s)[1]) for s in SUITE_CONTRACT.specs})
        if index == 0:
            raise truncated(SUITE, keep)
        return suite_remainder(schema, state)

    outcome = run_with_continuation(schema=Suite, contract=SUITE_CONTRACT, call=call)

    assert told[1]["qa"] == [c["test_id"] for c in QA], "every QA case was kept"
    assert told[1]["developer"] == ["UT-001"], "and the one developer case that closed"
    assert [c.test_id for c in outcome.merged.developer] == ["UT-001", "UT-002"]


def test_an_identity_is_held_across_both_lists() -> None:
    """`test_id` is unique across the whole suite, so a moved case is not a new one."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(SUITE, 150)
        held = set(state.all_identities())
        # The model returns an already-accepted QA case under `developer`.
        return answered(
            schema,
            {
                "qa": [c for c in QA if c["test_id"] not in held],
                "developer": [QA[0], *[c for c in DEV if c["test_id"] not in held]],
            },
        )

    outcome = run_with_continuation(schema=Suite, contract=SUITE_CONTRACT, call=call)

    ids = [c.test_id for c in outcome.merged.developer]
    assert QA[0]["test_id"] not in ids, "it is already held, so it is discarded"
    assert ids == [c["test_id"] for c in DEV]


def test_progress_in_either_list_continues_the_loop() -> None:
    """A part that added only developer cases has still made progress."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated({"schema_version": 1, "qa": QA, "developer": []}, 150)
        if index == 1:
            # Nothing new in `qa`; one new developer case. Still progress.
            raise truncated({"schema_version": 1, "qa": [], "developer": DEV[:1]}, 200)
        return suite_remainder(schema, state)

    outcome = run_with_continuation(schema=Suite, contract=SUITE_CONTRACT, call=call)

    assert outcome.parts_used == 3
    assert [c.test_id for c in outcome.merged.developer] == [c["test_id"] for c in DEV]


def test_a_part_adding_to_neither_list_still_stalls() -> None:
    """The progress bound spans the collections rather than being weakened by them."""
    call = script(truncated(SUITE, 150), truncated({"qa": QA[:1], "developer": []}, 150))

    with pytest.raises(IncompleteOutput) as caught:
        run_with_continuation(schema=Suite, contract=SUITE_CONTRACT, call=call)

    assert caught.value.details["continuation_outcome"] == "stalled"


def test_a_revised_case_under_a_held_id_is_a_conflict_in_either_list() -> None:
    """What `secondary_collections` could not express, and why `also` exists."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(SUITE, 150)
        clash = {"test_id": QA[0]["test_id"], "title": "REWRITTEN"}
        return answered(schema, {"qa": [clash], "developer": DEV})

    with pytest.raises(IncompleteOutput) as caught:
        run_with_continuation(schema=Suite, contract=SUITE_CONTRACT, call=call)

    conflicts = caught.value.details[CONTINUATION_DETAIL_KEY]["conflicts"]
    assert conflicts[0]["kind"] == "divergent_item"
    assert conflicts[0]["collection"] == "qa"


def test_the_merged_suite_faces_both_minimums() -> None:
    """`Suite` requires two of each, and a continuation cannot dodge either."""

    def call(schema: type[BaseModel], index: int, state: ContinuationState) -> Any:
        if index == 0:
            raise truncated(SUITE, 150)
        return answered(schema, {"qa": QA[1:], "developer": []})

    with pytest.raises(ValidationError, match="developer"):
        run_with_continuation(schema=Suite, contract=SUITE_CONTRACT, call=call)


def test_the_part_model_offers_both_lists_with_neither_minimum() -> None:
    """A continuation may legitimately have nothing left for one list."""
    part = continuation_part_model(Suite, SUITE_CONTRACT)

    assert set(part.model_fields) == {"qa", "developer"}
    assert part.model_validate({"qa": [], "developer": DEV[:1]}).qa == []
    assert part.model_validate({}).developer == []
    with pytest.raises(ValidationError):
        Suite.model_validate({"qa": QA, "developer": DEV[:1]})


def test_the_multi_collection_envelope_round_trips_and_is_gated() -> None:
    state = ContinuationState(contract=SUITE_CONTRACT)
    state.items.append(QA[0])
    state.identities.append(QA[0]["test_id"])
    state.extra.setdefault("developer", []).append(DEV[0])
    state.extra_identities.setdefault("developer", []).append(DEV[0]["test_id"])

    envelope = json.loads(json.dumps(state.to_envelope()))
    restored = ContinuationState.from_envelope(envelope, SUITE_CONTRACT)

    assert restored is not None
    assert restored.extra == state.extra
    assert restored.extra_identities == state.extra_identities
    assert restored.all_identities() == [QA[0]["test_id"], DEV[0]["test_id"]]
    assert restored.accepted_count == 2

    # A collection this contract does not declare means different rules.
    assert (
        ContinuationState.from_envelope({**envelope, "extra": {"unknown": [{}]}}, SUITE_CONTRACT)
        is None
    )
    # Bodies and identities must stay parallel, or de-duplication is unsound.
    assert (
        ContinuationState.from_envelope(
            {**envelope, "extra_identities": {"developer": []}}, SUITE_CONTRACT
        )
        is None
    )
    # And the same envelope is refused by a single-collection contract.
    assert ContinuationState.from_envelope(envelope, CONTRACT) is None


def test_the_metrics_break_the_count_down_by_collection() -> None:
    """'How far did it get?' is two numbers for a suite, not one."""
    state = ContinuationState(contract=SUITE_CONTRACT)
    state.items.extend(QA)
    state.identities.extend(c["test_id"] for c in QA)
    state.extra["developer"] = [DEV[0]]
    state.extra_identities["developer"] = [DEV[0]["test_id"]]

    metrics = state.to_metrics()

    assert metrics["accepted"] == 4
    assert metrics["accepted_by_collection"] == {"qa": 3, "developer": 1}


def test_the_declared_suite_contract_matches_the_real_generation_model() -> None:
    """A contract naming a field its schema does not have would never fire."""
    from app.testgen.schemas import GeneratedTestSuite
    from app.testgen.service import SUITE_CONTINUATION

    for spec in SUITE_CONTINUATION.specs:
        assert spec.name in GeneratedTestSuite.model_fields, spec.name
        assert spec.identity_fields == ("test_id",)
    part = continuation_part_model(GeneratedTestSuite, SUITE_CONTINUATION)
    assert set(part.model_fields) == {"qa", "developer"}
