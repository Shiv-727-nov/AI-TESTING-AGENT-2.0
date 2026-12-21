"""Two-stage flow reconstruction contracts (M3).

Single-pass generation asks a model to mint an `action_id` namespace and then
reference it correctly later in the same response. Observed behaviour on at
least one model is to emit navigation edges citing actions it never declared —
a dangling reference the `Flow` validator rejects, and which no amount of
prompt instruction fixed.

This module splits the request in two, so the second half is a *closed-set*
problem of the kind the traceability rules already solve reliably:

* **Stage 1** produces a `FlowDraft` — everything except navigation.
* **Stage 2** produces navigation only, against a schema built from stage 1's
  actual IDs, so an unknown `action_id` is not representable.

`assemble_flow` then joins them into the existing `app.schemas.Flow`, which is
unchanged and remains the only persisted contract. Every validator the
single-pass path runs still runs here, on the assembled artifact.

**The stages neither weaken nor strengthen the contract.** They add no
validation of their own: `Flow` decides what is acceptable, so a response the
single-pass path would accept is accepted here too, and vice versa. A stage-2
edge naming a real action on the *wrong* screen is still rejected at assembly,
because JSON Schema cannot express "an action on *this* edge's from-screen" —
that rule stays where it already was, in `Flow._check_references`. A rejected
assembly is a repairable output failure, never a silent fix-up, and no
reference is ever discarded.

**Known gap.** Stage 1 returning no actions is accepted, because `Flow`
permits a screen with none and traceability can only check the claims that are
present — it has no way to know a claim is *missing*. Stage 2 then legitimately
emits null-triggered edges and the run succeeds. See
`tests/test_flow_staged.py` -> "zero actions" for the pinned behaviour.

The module is pure: no database, no vendor SDK, no network.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import BaseModel, Field, create_model, model_validator
from pydantic_core import PydanticCustomError

from app.flow.references import SourcedNavigationEdge
from app.flow.screen_ids import normalize_walkthrough_screen_ids
from app.schemas.common import ContractModel, Identifier, NonEmptyStr
from app.schemas.flow import Action, Element, Flow, NavigationEdge, Rule, Screen
from app.schemas.source import SourceRef, SourceRefs


class FlowDraft(ContractModel):
    """Stage 1's output: a flow with its navigation not yet written.

    Deliberately `Flow` minus `navigation`, field for field, so stage 1 is
    validated by building the real thing (`to_flow`) rather than by a
    second-hand copy of its rules. Omitting the field — rather than allowing an
    empty list — is what stops the model volunteering navigation before it has
    the IDs to reference.
    """

    schema_version: Literal[1] = 1
    name: NonEmptyStr
    description: NonEmptyStr | None = None
    entry_screen_id: Identifier | None = None
    screens: list[Screen] = Field(min_length=1)
    rules: list[Rule] = Field(default_factory=list, description="Rules spanning the whole flow.")
    source_refs: SourceRefs

    def to_flow(self, navigation: Sequence[NavigationEdge] = ()) -> Flow:
        """Assemble the persisted contract, running all of its validation.

        Raises `pydantic.ValidationError` exactly as a single-pass response
        would, which is what lets the service treat a bad draft and a bad
        one-shot answer as the same repairable failure.
        """
        return Flow(
            schema_version=self.schema_version,
            name=self.name,
            description=self.description,
            entry_screen_id=self.entry_screen_id,
            screens=self.screens,
            navigation=list(navigation),
            rules=self.rules,
            source_refs=self.source_refs,
        )

    def screen_ids(self) -> list[str]:
        """Declared screen IDs, in document order."""
        return [screen.screen_id for screen in self.screens]

    def action_ids(self) -> list[str]:
        """Every declared `action_id`, deduplicated, in document order.

        Flattened across screens because that is the granularity a JSON Schema
        `enum` can express. `action_id` is unique only *within* a screen, so two
        screens may legitimately share one; the set is therefore the union, and
        the per-screen rule stays with `Flow._check_references`.
        """
        seen: dict[str, None] = {}
        for screen in self.screens:
            for action in screen.actions:
                seen[action.action_id] = None
        return list(seen)

    def actions_by_screen(self) -> dict[str, list[str]]:
        """Screen ID -> its action IDs, for the stage-2 prompt's index."""
        return {
            screen.screen_id: [action.action_id for action in screen.actions]
            for screen in self.screens
        }

    def iter_source_refs(self) -> Iterator[SourceRef]:
        """Every reference in the draft, mirroring `Flow.iter_source_refs`."""
        yield from self.source_refs
        for rule in self.rules:
            yield from rule.source_refs
        for screen in self.screens:
            yield from screen.iter_source_refs()


class NavigationPlan(ContractModel):
    """Stage 2's output: navigation edges and nothing else.

    Carries **no validation of its own**. `Flow` is the authoritative contract,
    and a stage must not reject output the single-pass path would accept —
    otherwise the same model response succeeds one way and fails the other.
    `Flow` permits duplicate navigation edges, so this does too; every rule
    that does apply is applied by `Flow` at assembly.

    Also the permissive base used when stage 1 declared no actions at all:
    there is then no enum to build, and `build_navigation_model` constrains
    `action_id` to null instead.
    """

    navigation: list[NavigationEdge] = Field(default_factory=list)


# `ObservedScreen` says in the request what `Screen` leaves to prose, and its
# docstring is deliberately one line because Pydantic sends a model's docstring
# to the provider as the schema's `description`.
#
# `Screen` gives `elements` and `actions` a default, so they are absent from the
# JSON Schema's `required` list: a screen object carrying neither is a complete
# answer as far as the request is concerned. A live 24-segment walkthrough came
# back as three screens with `"elements": []` and `"actions": []` on every one -
# schema-valid, and then refused by the completeness gate with all twelve
# recorded controls unrepresented, which is the failure this fixes. The prose
# had asked, naming every control on every screen.
#
# Requiring the fields does not by itself require them to be *populated*, and
# the recorded answer wrote both keys and left them empty, so the count is what
# carries the demand - see `build_stage1_model`, which enforces it per screen.
# This type closes the half that can be stated in the schema: a model is no
# longer free to omit the fields altogether, and the request now says that the
# lists are expected rather than optional. `minItems` would state the rest, but
# it is refused semantically once the bound is large and is dropped from every
# sent schema (`app.llm.gemini`), and `prefixItems` is not a field of
# `google.genai.types.JSONSchema`.
#
# What it accepts is identical to `Screen` once the counts are met, and it is
# used for the staged path's observed screens alone - prose records no screens
# and builds no narrowed model. `finalize_draft` re-validates through the base
# `FlowDraft`, so this type never reaches the artifact.
class ObservedScreen(Screen):
    """A screen of an observed capture: its evidence and contents are required."""

    elements: list[Element]
    actions: list[Action]
    #: **The third field of the same class, closed for the same reason.** A
    #: two-batch walkthrough on 2026-10-25 returned a screen carrying 64
    #: elements that cited five valid segments, two actions that cited two
    #: more, and `source_refs: []` of its own - and the run was refused with
    #: `screens[0] - screen carries no source_refs`. The answer was not
    #: ungrounded; the *field* was absent, because `SourceRefs` carries
    #: `default_factory=list` and a defaulted field is not in the JSON
    #: Schema's `required` array, so a constrained decoder may omit it. That
    #: is the mechanism `app.testgen.schemas.GeneratedQATestCase` records
    #: after fifteen QA cases came back with no citations at all.
    #:
    #: Required here, and deliberately **without** a minimum, for the reason
    #: that class also states: `min_length` would make an empty list a *parse*
    #: error naming no screen, while letting it parse hands it to
    #: `app.flow.traceability`, which reports `missing_refs` per screen with
    #: its path and is repairable. `app.flow.screen_refs` runs before that and
    #: recovers the citation from real evidence where there is any.
    source_refs: list[SourceRef]


@dataclass(frozen=True)
class ScreenRequirement:
    """What one observed screen must contain, as stage 1 is asked for it.

    `screen_key` is the recorder's own key, used only to label the slot in the
    prompt; the model still mints its own `screen_id`. The two minima come from
    `SourceEvidence.screen_requirements`.
    """

    screen_key: str
    min_elements: int = 0
    min_actions: int = 0


class WalkthroughFlowDraft(FlowDraft):
    """`FlowDraft` whose screen ids are normalized before they are validated.

    **The walkthrough-only half of the Toolshop fix.** A capture's evidence is a
    sequence of visited URLs, so the most natural name a model can give a screen
    is its route - and a route contains `/`, which `Identifier` forbids. Four of
    eight screen ids in a real stage-1 answer were routes, and the whole
    response was refused on those four characters while being otherwise correct
    and not truncated.

    `mode="before"` is what makes this work at all: the rewrite has to happen
    while the illegal id still exists, which is only true ahead of Pydantic's
    own field validation. `app.flow.screen_ids` does the rewriting and also
    updates every reference to a renamed screen, so the draft stays internally
    consistent rather than merely legal.

    **Scoped by construction, not by a flag read at runtime.** This class is
    used by the capture stage-1 schema and by nothing else: the document path
    builds `DocumentBatchDraft` and the transcript path its own models, both on
    plain `FlowDraft`, so neither sees this validator and neither changes. That
    is the guard - a separate type - rather than a condition inside a shared
    one.

    Nothing is relaxed. `Identifier` is untouched, the normalized value is still
    validated against it, and an id normalisation cannot rescue still fails.
    """

    #: Set to `{old: new}` for the ids this draft had to rename, so a caller can
    #: record what was changed rather than discovering it from a diff. Excluded
    #: from the model's fields - it is a note about the parse, not part of the
    #: contract - and therefore never reaches a stored artifact.
    _screen_id_renames: ClassVar[dict[str, str]] = {}

    @model_validator(mode="before")
    @classmethod
    def _normalize_screen_ids(cls, payload: Any) -> Any:
        normalized, renames = normalize_walkthrough_screen_ids(payload)
        if renames:
            cls._screen_id_renames = renames
        return normalized


def build_stage1_model(
    requirements: Sequence[ScreenRequirement],
    *,
    base: type[BaseModel] | None = None,
) -> type[BaseModel]:
    """A `FlowDraft` asking for as many screens as the source observed.

    `screens` stays a homogeneous `list[Screen]` and carries one constraint the
    base contract does not: `min_length` equal to the number of observed
    screens, so a draft answering a fifteen-screen walkthrough with two screens
    does not validate. The order of `requirements` still matters, but only to
    the prompt, which lists the same keys.

    **The floor is a validation rule, not a request.** `app.llm.gemini` strips
    array bounds from the schema it sends, so the provider is asked for a plain
    list and Pydantic rejects a short one afterwards. That is deliberate: a
    stage-1 request carrying `minItems: 15` was refused outright with `400
    INVALID_ARGUMENT`, while the same schema at `minItems: 1` or `2` had always
    been accepted, so the bound could not both be sent and be large. The cost is
    one repair round in the case the provider used to make unrepresentable.

    **Why the minimums are total rather than per screen.** An earlier version
    made `screens` a positional tuple — one slot per observed screen, each
    carrying its own bounds for elements and actions. Pydantic renders that as
    `prefixItems`, which is not a field of `google.genai.types.JSONSchema` and
    must not be sent. `tests/test_provider_schema.py` pins the replacement
    against the SDK, and pins that the sent schema does not vary with the size
    of the catalogue — which is what makes a large run no riskier than a small
    one.

    **Nothing the slots enforced is now unenforced.**
    `app.flow.completeness.validate_completeness` is the authority and checks
    the evidence *per observation*: every recorded interaction cited by some
    action, every recorded control matched to an element of its own. The slots
    only ever carried a floor — "at least one action on this screen" — which a
    draft representing one of nine interactions already cleared. The per-screen
    expectation is still asked for in words; see
    `app.flow.prompt.build_stage1_prompt`.

    No `max_length`: a cap was a side effect of positional slots, not a rule
    anyone stated, and a model describing one observed screen as two would have
    no way to say so and no repair path. Completeness judges what the screens
    cite, not how many there are.

    **What the sent schema now carries, and what it still does not.** The
    screens are `ObservedScreen`, so `elements` and `actions` are `required`
    properties of every screen object the model is asked for - the keyword that
    fixed the reported failure, where a model answered with bare screens
    because nothing obliged it to write those fields. The per-screen *counts*
    remain local-only, for the same reason they were dropped before: they
    cannot be expressed without `minItems` or `prefixItems`.

    **The element count is enforced, though, which it previously was not.** The
    validator below checks screen `i` against requirement `i` - the positional
    contract the prompt states in words and `_reconstruct_actions` already
    relies on - so a draft that answers a nine-control screen with two elements
    is rejected here, naming that screen and both numbers, instead of reaching
    `validate_completeness` as nine separate unrepresented controls. Both gates
    still run; this one fails earlier and more legibly, and it fails as a
    repairable output error. The action count is deliberately not enforced:
    stage 1b writes the actions.

    `base` replaces `FlowDraft` as the contract the narrowed model extends. The
    capture path passes `WalkthroughFlowDraft`, which normalizes route-shaped
    screen ids before validation; every other caller leaves it unset and gets
    exactly the model it got before.

    Raises `ValueError` with no requirements: the caller should use plain
    `FlowDraft` when the source records no screens.
    """
    if not requirements:
        raise ValueError("cannot build a stage-1 schema with no observed screens")

    bounds = tuple(
        (requirement.screen_key, requirement.min_elements) for requirement in requirements
    )

    def _check_observed_minimums(self: Any) -> Any:
        """Each screen declares at least as many elements as it had controls.

        **Elements only, never actions.** An empty `actions` list is a correct
        stage-1 answer: stage 1b asks for each screen's actions in its own call,
        precisely because stage 1 reliably returns none, and `finalize_draft`
        checks controls here for the same division of labour. Requiring actions
        at this gate would reject the answer the pipeline is built to expect.

        **What it accepts is unchanged; what it reports is not.** The rule is
        the same comparison it always was. It is raised as a
        `PydanticCustomError` so the rejection carries a stable type slug and a
        machine-readable shortfall per screen, instead of one `value_error`
        whose entire diagnosis was a sentence that had to be read by eye. A
        real run was refused for sixteen screens at once and the stored problem
        list held a single 2,000-character string; `ctx["shortfalls"]` is that
        same information as data, and `app.llm` carries it through to
        `output_problems`. No source text, no page content and no credential
        can reach it - a screen id the model minted, the recorder's own screen
        key, and two integers.
        """
        problems: list[str] = []
        shortfalls: list[dict[str, Any]] = []
        for index, (screen_key, min_elements) in enumerate(bounds):
            if index >= len(self.screens):
                break
            screen = self.screens[index]
            declared = len(screen.elements)
            if declared < min_elements:
                problems.append(
                    f"screens[{index}] ({screen.screen_id!r}, observed as "
                    f"{screen_key!r}) declares {declared} element(s); "
                    f"{min_elements} control(s) were recorded on that screen and "
                    "each needs an element of its own"
                )
                shortfalls.append(
                    {
                        "path": f"screens.{index}.elements",
                        "screen_id": screen.screen_id,
                        "screen_key": screen_key,
                        "declared": declared,
                        "required": min_elements,
                    }
                )
        if problems:
            raise PydanticCustomError(
                "elements_below_recorded_controls",
                "; ".join(problems),
                {
                    "shortfalls": shortfalls,
                    "screens_short": len(shortfalls),
                    "elements_declared": sum(item["declared"] for item in shortfalls),
                    "elements_required": sum(item["required"] for item in shortfalls),
                },
            )
        return self

    return create_model(
        "ObservedFlowDraft",
        # `base` is how the capture path opts into screen-id normalisation
        # without the document or transcript paths inheriting it. Defaulted to
        # the plain contract so any existing caller is unchanged.
        __base__=base or FlowDraft,
        screens=(list[ObservedScreen], Field(min_length=len(requirements))),
        __validators__={
            "_check_observed_minimums": model_validator(mode="after")(_check_observed_minimums)
        },
    )


class ScreenActions(ContractModel):
    """Stage 1b's output: the actions of **one** screen, and nothing else.

    Deliberately not a `Screen`. Stage 1 answered a fifteen-screen walkthrough
    with fifteen screens, every recorded control represented, and zero actions —
    twice, at a prompt that says in as many words that an empty `actions` list
    on a screen whose interactions were recorded is a loss of evidence. Nothing
    in the contract required otherwise: `actions` is optional and unbounded, and
    the bounds that would fix that (`minItems`, a positional tuple) are the two
    constructs the provider has already refused.

    So the request is made smaller instead of the schema stricter. Every
    successful stage-1 call on record was a 5- or 14-segment catalogue; none
    above that has ever succeeded. One screen at a time puts every action
    request back in that range, which is the only regime with evidence behind
    it.

    The shape carries no bounds of its own, so it is identical whatever the
    screen holds — see `build_screen_actions_model` for the one narrowing.
    """

    actions: list[Action] = Field(default_factory=list)


def _literal(values: Sequence[str]) -> Any:
    """`Literal[...]` over `values`, which Pydantic renders as a JSON `enum`.

    A single value renders as `const`, which the Gemini provider's schema
    reduction already rewrites to a one-value `enum`, so both shapes survive
    the trip to a provider that only accepts the `enum` keyword.
    """
    return Literal[tuple(values)]  # type: ignore[valid-type]


def build_screen_actions_model(element_ids: Sequence[str] = ()) -> type[BaseModel]:
    """`ScreenActions` narrowed to one screen's declared elements.

    Two narrowings, both the closed-set mechanism `build_navigation_model`
    already relies on:

    * `element_id` becomes an enumeration of the elements stage 1 declared on
      *this* screen, so an action cannot name a control that is not there.
      Nullable, because `Action` permits no triggering element and a screen may
      legitimately declare none — in which case null is the only legal value,
      which is strictly honest.
    * `source_refs` becomes a required key. An action that cites nothing is an
      action traceability will reject anyway; requiring the key means the
      decoder is never offered "close the object" before the citation is
      written.

    **Nothing here scales with the *evidence*** — the enum is bounded by the
    screen's own element list, never by the segment catalogue or the
    interaction count, so a longer capture of the same screen does not produce
    a larger schema.

    **It does scale with the application**, which is a different claim and the
    one this docstring used to run together with the first. A screen's element
    list is as long as the screen is wide, and on 2026-10-30 a YouTube Music
    `watch` screen declared 222 of them: a 222-value enum, which Vertex refused
    with HTTP 400 `INVALID_ARGUMENT` after the same stage had been accepted on
    the same run at 125 (`home`) and 73 (`search`). See
    `app.flow.action_schema`, which measures that one dimension and sends
    `build_compact_screen_actions_model` instead when it is past what the
    provider has been observed to accept. This builder stays the default and
    stays the preference.
    """
    element_ref: Any = _literal(element_ids) | None if element_ids else None

    action = create_model(
        "ScreenAction",
        __base__=Action,
        element_id=(element_ref, None),
        source_refs=(list[SourceRef], Field(...)),
    )
    return create_model(
        "DeclaredScreenActions",
        __base__=ScreenActions,
        actions=(list[action], Field(default_factory=list)),  # type: ignore[valid-type]
    )


def build_compact_screen_actions_model(element_ids: Sequence[str] = ()) -> type[BaseModel]:
    """`ScreenActions` for a screen too wide to enumerate, with the same guarantee.

    The alternative to `build_screen_actions_model` for the one case that
    builder cannot serve: a screen declaring more elements than the provider
    accepts in a single enumeration. `element_id` becomes an ordinary
    `Identifier`, so the request's size is constant in the screen's width, and
    the closed set is enforced by a validator on the parsed response instead of
    by constrained decoding.

    **Nothing is given up except *when* a bad reference is caught**, which is
    exactly the trade `app.flow.navigation_schema` documents for the same
    problem one stage later:

    * the set is still closed. An `element_id` outside `element_ids` raises
      here, in the same words `Screen` uses, so it is refused by this stage
      rather than surviving to assembly;
    * that refusal is a schema-shaped output failure, which is what
      `FlowService._run_stage` repairs within `flow_repair_attempts` — so the
      model is told what it got wrong and asked again, with the element list
      already in the prompt;
    * `source_refs` stays required, for the reason
      `build_screen_actions_model` gives: a decoder offered "close the object"
      before the citation is written takes it.

    **No element is withheld to make the request smaller.** All of them stay in
    the prompt and all of them stay legal; only the enum is dropped. Reducing
    the list to fit a ceiling would make a wide screen unreconstructable, which
    is the failure mode this exists to prevent rather than to re-create.

    With no declared elements the field is null-only, which is what
    `build_screen_actions_model` does in the same situation.
    """
    allowed = tuple(element_ids)
    element_ref: Any = (Identifier | None) if allowed else None

    action = create_model(
        "CompactScreenAction",
        __base__=Action,
        element_id=(element_ref, None),
        source_refs=(list[SourceRef], Field(...)),
    )

    def _check_declared(self: BaseModel) -> BaseModel:
        """Every cited element is one this screen declared.

        The rule `build_screen_actions_model` gets from the provider for free.
        Phrased as `Screen` phrases it, so a repair prompt built from this
        reads the same as one built from an assembly rejection.
        """
        known = set(allowed)
        problems = [
            f"actions[{index}].element_id {item.element_id!r} does not match any "
            f"element declared on this screen"
            for index, item in enumerate(getattr(self, "actions", ()) or ())
            if item.element_id is not None and item.element_id not in known
        ]
        if problems:
            raise ValueError("; ".join(problems))
        return self

    return create_model(
        "CompactScreenActions",
        __base__=ScreenActions,
        actions=(list[action], Field(default_factory=list)),  # type: ignore[valid-type]
        __validators__={"_check_declared_elements": model_validator(mode="after")(_check_declared)},
    )


def attach_screen_actions(draft: FlowDraft, actions: Mapping[str, Sequence[Action]]) -> FlowDraft:
    """Return `draft` with stage 1b's actions on the screens it ran for.

    Deterministic: screens keep their order, each screen's actions keep the
    order the model returned them in, and a screen absent from `actions` is
    carried through untouched — which is what leaves a prose-sourced flow, where
    no screen has recorded interactions and stage 1b never runs, exactly as
    stage 1 wrote it.

    Replacing rather than merging is the honest join: for a screen stage 1b ran
    for, stage 1b is the answer to "what happens on this screen", and keeping a
    stage-1 action alongside it would mean two claims about one question with no
    rule for choosing. Re-validated through `FlowDraft` so the narrowed
    per-screen types never leak into the artifact, exactly as `assemble_flow`
    does for stage 2's edges.
    """
    updated = [
        screen.model_copy(update={"actions": list(actions[screen.screen_id])})
        if screen.screen_id in actions
        else screen
        for screen in draft.screens
    ]
    return FlowDraft.model_validate(draft.model_copy(update={"screens": updated}).model_dump())


def build_navigation_model(screen_ids: Sequence[str], action_ids: Sequence[str]) -> type[BaseModel]:
    """A `NavigationPlan` whose IDs are constrained to what stage 1 declared.

    The point of the exercise: `from_screen_id`, `to_screen_id` and `action_id`
    become enumerations of real IDs, so schema-constrained decoding cannot
    produce an unknown reference. This is the same mechanism that makes
    `source_refs` reliable — a closed catalogue the model picks from instead of
    a namespace it has to remember inventing.

    `action_id` stays nullable, because the `Flow` contract allows an edge with
    no triggering action and the source often describes one (an automatic
    redirect). With no declared actions it is nullable *only*, which is
    strictly honest: there is nothing legal to cite.

    Raises `ValueError` when there are no screens — stage 1 cannot have
    validated in that state, so reaching here means a caller bug.
    """
    if not screen_ids:
        raise ValueError("cannot build a navigation schema with no declared screens")

    screen_ref = _literal(screen_ids)
    action_ref: Any = _literal(action_ids) | None if action_ids else None

    edge = create_model(
        "DeclaredNavigationEdge",
        __base__=NavigationEdge,
        from_screen_id=(screen_ref, ...),
        to_screen_id=(screen_ref, ...),
        action_id=(action_ref, None),
    )
    return create_model(
        "DeclaredNavigationPlan",
        __base__=NavigationPlan,
        navigation=(list[edge], Field(default_factory=list)),  # type: ignore[valid-type]
    )


def assemble_flow(draft: FlowDraft, plan: NavigationPlan) -> Flow:
    """Join the two stages into the persisted contract.

    Deterministic: no reordering, no deduplication, no dropping. Every edge
    stage 2 produced is carried through, and `Flow`'s own validator decides
    whether the result is acceptable — including the per-screen `action_id`
    rule a flat enum cannot enforce.

    Stage 2's edges are re-validated as plain `NavigationEdge`s so the
    dynamically narrowed types never leak into the persisted artifact.
    """
    edges = [NavigationEdge.model_validate(edge.model_dump()) for edge in plan.navigation]
    return draft.to_flow(edges)


#: Replaced in a variant's model name so a screen ID cannot produce an
#: unusable class name. The IDs are already slugs, so this is belt-and-braces.
_UNSAFE_MODEL_CHARS = re.compile(r"[^0-9A-Za-z_]")


def _variant_name(screen_id: str, index: int) -> str:
    """A stable, unique class name for one screen's navigation variant."""
    return f"NavigationFrom_{index}_{_UNSAFE_MODEL_CHARS.sub('_', screen_id)}"


def build_scoped_navigation_model(
    screens: Sequence[Screen], *, require_source_refs: bool = False
) -> type[BaseModel]:
    """A navigation plan whose `action_id` is scoped to *its own* from-screen.

    The second half of a fix whose first half was not enough. Splitting
    navigation into its own stage closed the case where an edge named an action
    no screen had declared; `app.flow.staged.build_navigation_model` constrains
    `action_id` to the draft's action IDs — but **flattened across every
    screen**, because its docstring assumed per-screen scoping was beyond what a
    JSON Schema `enum` could express.

    That assumption was wrong, and a real run proved the gap: an edge leaving
    `review_order_screen` cited `change_address`, an action declared on the
    *address* screen. Every ID in the enum was legal, so constrained decoding
    had no reason to refuse it, and `Flow._check_references` rejected the whole
    run after the call was paid for.

    A `oneOf` over one variant per screen does express it. Each variant pins
    `from_screen_id` to a single screen and narrows `action_id` to the actions
    that screen declared — nullable, because an automatic redirect has no
    trigger, and **null-only** for a screen with no actions, which is the
    strictly honest constraint: there is nothing legal to cite. Pydantic
    discriminates on `from_screen_id`, so the model picks a screen and is then
    held to that screen's actions.

    `to_screen_id` stays the full set of screens: an edge may lead anywhere.

    Transcript-only on purpose. The walkthrough path keeps
    `build_navigation_model` unchanged — this is a new builder beside it, not a
    replacement, so that pipeline's schema is byte-identical.

    `require_source_refs` additionally puts `source_refs` in each variant's
    `required` array, so the decoder must cite evidence for every edge. It is
    **off by default** and the document path is the only caller that passes it:
    an edge is a claim `app.flow.traceability.walk_claims` demands references
    for, and the CivicDesk failure showed that a claim whose `source_refs` is
    optional in the request will eventually come back without any, whatever the
    prose says. Defaulted off so the transcript path's request stays
    byte-identical until it is migrated deliberately, and the walkthrough path —
    which uses `build_navigation_model`, not this — is untouched either way.

    Raises `ValueError` with no screens; stage A cannot have validated in that
    state, so reaching here means a caller bug.
    """
    if not screens:
        raise ValueError("cannot build a navigation schema with no declared screens")

    edge_base: type[BaseModel] = SourcedNavigationEdge if require_source_refs else NavigationEdge

    # First occurrence wins. A duplicate `screen_id` cannot be a discriminator
    # value twice, and `Flow._check_references` is what reports the duplicate.
    unique: dict[str, Screen] = {}
    for screen in screens:
        unique.setdefault(screen.screen_id, screen)

    screen_ref = Literal[tuple(unique)]  # type: ignore[valid-type]
    variants: list[type[BaseModel]] = []
    for index, (screen_id, screen) in enumerate(unique.items()):
        action_ids = [action.action_id for action in screen.actions]
        # Null-only when the screen declares nothing: an edge leaving it has no
        # action it could legally name.
        action_ref: Any = (
            Literal[tuple(action_ids)] | None  # type: ignore[valid-type]
            if action_ids
            else None
        )
        variants.append(
            create_model(
                _variant_name(screen_id, index),
                __base__=edge_base,
                from_screen_id=(Literal[screen_id], ...),  # type: ignore[valid-type]
                to_screen_id=(screen_ref, ...),
                action_id=(action_ref, None),
            )
        )

    if len(variants) == 1:
        # A discriminated union needs two members; one screen needs no
        # discrimination, and the single variant already pins everything.
        edge: Any = variants[0]
    else:
        # `Union[...]` subscripted with a runtime tuple: the `X | Y` form
        # cannot be built from a variable-length sequence.
        edge = Annotated[
            Union[tuple(variants)],  # noqa: UP007  # type: ignore[valid-type]
            Field(discriminator="from_screen_id"),
        ]

    return create_model(
        "ScreenScopedNavigationPlan",
        __base__=NavigationPlan,
        navigation=(list[edge], Field(default_factory=list)),  # type: ignore[valid-type]
    )
