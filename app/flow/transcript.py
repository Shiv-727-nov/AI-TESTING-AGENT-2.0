"""Transcript flow reconstruction: evidence extraction, merge and coverage (M3).

A recorded walkthrough and a QA conversation are not the same kind of source,
and one prompt cannot serve both. A walkthrough writes one segment per observed
fact, so `app.flow.completeness` can say exactly what the flow must represent. A
transcript carries its requirements in prose, spread across speaker turns,
restated, hedged, and mixed with meeting noise — and the single stage-1 call it
used to get summarised 150 segments into eleven screens and sixteen rules while
leaving most of the requirement-bearing detail out. Nothing caught it, because
traceability can only check the claims that *are* there.

So the transcript path inserts a canonical representation between the source and
the flow::

    SourceSegments -> chunks -> TranscriptEvidence -> merged evidence
                   -> Flow -> coverage audit -> targeted repair -> Flow

`TranscriptEvidence` is the unit the audit can reason about: one requirement,
one or more original `seg_...` citations, and a standing that says whether the
conversation *established* it, merely *suggested* it, or left it open. That is
what makes "is every requirement represented?" answerable at all, and the answer
is deliberately not "what fraction of segments got cited" — a transcript is full
of greetings and acknowledgements that no flow should contain.

**Language is content, not control flow.** Nothing here matches English words.
Categories are a closed enum the extractor fills, de-duplication compares
Unicode-normalised text, and the audit compares citations and claim shapes. The
same code runs for English, Hinglish, transliterated or Tamil input, and the
original segment text is never rewritten — `source_refs` always name the
segments the ingestion layer stored.

The module is pure: no database, no vendor SDK, no network, no provider calls.
"""

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, create_model

# `_UNSAFE_MODEL_CHARS` moved with the navigation builder below and is still
# what this module's patch variants sanitize their class names with: both
# builders name one variant per screen, so they share the one rule.
from app.flow.staged import (
    _UNSAFE_MODEL_CHARS,
    build_scoped_navigation_model,
)
from app.schemas.common import ContractModel, Identifier, NonEmptyStr
from app.schemas.enums import SourceConfidence
from app.schemas.flow import Action, Element, Flow, NavigationEdge, Rule, Screen
from app.schemas.source import SourceRef, SourceRefs, SourceSegment

#: Largest chunk of transcript, in characters, handed to one extraction call.
#: Deliberately conservative: every stage-1 call that has ever succeeded against
#: the configured provider was a small catalogue, and an extraction call that
#: runs out of output budget drops requirements silently — the failure this
#: module exists to prevent. Chunking is by *segment*, never mid-segment, so a
#: single oversized segment still travels whole.
CHUNK_MAX_CHARS = 6000

#: Largest number of segments **one provider call may see**, overlap included,
#: on top of the character bound. Characters alone do not bound a batch: a
#: conversation of many short turns packs far more segments into the same 6,000
#: characters, and it is the segment count — one finding per statement, each
#: with its own citations — that drives the *output* the call must produce. Past
#: the output ceiling a call is truncated, and truncation is deliberately not
#: repairable (`app.llm.base`), so this is a silent-loss risk rather than a
#: retryable one.
#:
#: **This bound counts what the provider receives, which is the correction that
#: matters here.** It used to count a chunk's *own* segments, with
#: `CHUNK_OVERLAP_SEGMENTS` riding on top — so a cap of 27 produced calls of 30,
#: and the "proven" 27-segment envelope it was justified by had been 27 segments
#: *in total*. The envelope was never the one that had been proven, and the
#: measured figures below were being compared against the wrong unit.
#:
#: 18 is sized from observed output, worst case rather than average. Across 21
#: real first-pass extraction calls the output ran 57.7–143.2 tokens per
#: segment; one call then truncated at 9,982 of a 10,000 ceiling, which puts
#: its *floor* density at 344 tokens per segment on a 29-segment batch. That
#: same chunk — identical segments, identical prompt, 5,430 input tokens — had
#: returned 1,774, 2,153 and 1,848 tokens on three earlier runs, so the tail is
#: fat on fixed input and sizing for the average is sizing for the wrong case.
#: At 18 segments the worst density ever *completed* uses 26% of the ceiling and
#: the truncating episode's density would use 62%, against 103% at 30 segments —
#: which is precisely why that call could not finish.
#:
#: 18 is also the smallest envelope that keeps the whole run inside
#: `flow_max_provider_calls_per_run`: 150 segments become 10 chunks, so the
#: worst case is 10 extractions + 10 second looks + synthesis + navigation +
#: `transcript_max_representation_batches` = 28 of 30. A smaller batch is safer
#: per call and buys more calls than the guard allows.
CHUNK_MAX_SEGMENTS = 18

#: Segments repeated at the head of the next chunk. A requirement is often
#: established across a question and its answer, so a boundary drawn between
#: them would hide it from both calls. Overlap costs duplicate evidence, which
#: `merge_evidence` is built to collapse.
CHUNK_OVERLAP_SEGMENTS = 3

#: Findings handed to one representation call. The same thesis as
#: `CHUNK_MAX_SEGMENTS`, one stage later: asked to represent an unbounded number
#: of requirements in a single bounded call, a model *summarises*. The 150-segment
#: run proved it — 183 findings, 172 of them requirement-bearing, and one
#: synthesis call answered with 13 screens, 36 rules, 2 validations and no
#: actions at all, stopping at 8,212 output tokens against a 14,000 ceiling. It
#: was not truncated; it condensed, which is precisely the failure the module
#: docstring records for the *original* single-call design.
#:
#: 20 is sized from the measured extraction calls, which produce roughly 30
#: findings in 2,000–3,700 output tokens. A rule is smaller than the finding it
#: represents, so 20 findings is comfortably inside a 6,000-token ceiling while
#: keeping the number of calls proportional to the evidence rather than to the
#: transcript's length.
EVIDENCE_BATCH_MAX_ITEMS = 20


class EvidenceCategory(StrEnum):
    """What kind of thing one piece of evidence is about.

    A closed set the extractor chooses from, so the audit can map a requirement
    onto the parts of `Flow` that could represent it without reading any prose.
    The values are identifiers, not English sentences: they are never matched
    against transcript text.
    """

    SCREEN = "screen"
    ELEMENT = "element"
    USER_ACTION = "user_action"
    NAVIGATION = "navigation"
    BUSINESS_RULE = "business_rule"
    VALIDATION = "validation"
    ERROR_BEHAVIOR = "error_behavior"
    API_CONTRACT = "api_contract"
    AUTHORIZATION = "authorization"
    SECURITY = "security"
    PAYMENT_BEHAVIOR = "payment_behavior"
    STATE_TRANSITION = "state_transition"
    CONCURRENCY = "concurrency"
    ACCESSIBILITY = "accessibility"
    BROWSER_SUPPORT = "browser_support"
    DATA_BEHAVIOR = "data_behavior"
    BOUNDARY = "boundary"
    RECOVERY_BEHAVIOR = "recovery_behavior"
    AMBIGUITY = "ambiguity"
    OPEN_QUESTION = "open_question"


class EvidenceStanding(StrEnum):
    """What the conversation did with this statement.

    The distinction the old single call had no way to make. A developer
    confirming behaviour and a tester proposing a case are both worth recording
    and are *not* the same claim, and a question nobody answered is neither.
    """

    #: Someone with authority over the behaviour stated it outright.
    CONFIRMED = "confirmed"
    #: Raised as a test idea or a proposal; not established as behaviour.
    SUGGESTED = "suggested"
    #: Explicitly left open, contradicted, or deferred for clarification.
    UNRESOLVED = "unresolved"


#: The standings a flow must account for. A suggestion is recorded and reported
#: but never becomes a product rule on its own authority — see the module
#: docstring and `CoverageReport.unrepresented`.
REQUIREMENT_BEARING = frozenset({EvidenceStanding.CONFIRMED, EvidenceStanding.UNRESOLVED})

#: Categories whose evidence is a question rather than a behaviour. These are
#: satisfied by being carried as an open item, not by being turned into a rule.
OPEN_CATEGORIES = frozenset({EvidenceCategory.AMBIGUITY, EvidenceCategory.OPEN_QUESTION})


class ClaimKind(StrEnum):
    """The parts of `Flow` a requirement can be represented by."""

    SCREEN = "screen"
    ELEMENT = "element"
    VALIDATION = "validation"
    ACTION = "action"
    NAVIGATION = "navigation"
    RULE = "rule"


#: Which claim shapes can represent which category. Structural, so it holds in
#: any language: a payment rule is not represented by a screen that happens to
#: cite the same turn, which is exactly the false "covered" the brief warns of.
#: Anything behavioural maps to a rule, because that is where `Flow` keeps
#: statements about how the system behaves.
#:
#: A rule is therefore acceptable for an `element`, `user_action` or
#: `navigation` finding too, and the widening is deliberately one-way. A
#: conversation does not only say *that* a control exists; it says what it does,
#: what it does **not** do, and how much of it there is — "the UI shows no
#: countdown while the account is locked", "results are twenty per page", "the
#: user is asked to sign in again". There is no control to declare for a
#: negative statement and no edge to draw for a page size, so the honest
#: representation is a rule, and rejecting it forced the alternative the
#: synthesis prompt explicitly forbids: inventing an element or an action that
#: nobody described. The reverse stays forbidden — a behavioural category still
#: accepts **only** a rule, so a payment rule is never satisfied by a screen.
#:
#: **The four structural categories are mutually satisfiable**, and that is the
#: second half of the same lesson. Which structural slot a statement about the
#: *shape* of the UI belongs in is genuinely ambiguous, and the extractor's
#: answer is a judgement made under load from noisy speech. "A coupon is entered
#: on the review page" is simultaneously a fact about a control, about a screen,
#: and — to a model reading a speaker say "now coupon behaviour" — about moving
#: to that part of the journey. A real run proved it both ways: the same two
#: segments came back `element` on one attempt and `navigation` on the next.
#:
#: On the `navigation` attempt the run failed. The flow had modelled the coupon
#: field honestly, as an element on the review screen with both segments cited,
#: and the audit refused it because `element` was not in the accepted set for a
#: `navigation` finding. The requirement was represented; the label disagreed.
#:
#: So among the structural kinds the flow is entitled to its own modelling
#: choice, and the audit asks the question that actually matters: is this
#: statement carried by a claim about structure that cites its segments? The
#: dangerous direction stays closed — a *behavioural* finding is still satisfied
#: only by a rule, so a payment rule is never "covered" by a screen that happens
#: to share a turn, which is the false positive this mapping exists to prevent.
#: `CoverageReport` reports how often a finding was matched by a kind other than
#: its own category, so the tolerance is visible rather than silent.
#: What a *behavioural* finding may be represented by. Both members state a
#: constraint; they differ only in where the constraint is pinned.
#:
#: `VALIDATION` belongs here because `Validation` is a rule in a more precise
#: location — `Flow`'s own field documents its `kind` as "required, format,
#: length, **range**", so a threshold on an input is a validation before it is
#: anything else. A real run proved the cost of excluding it: the conversation
#: established "minimum order is 1,000, a 999.99 cart is rejected, exactly 1,000
#: is accepted", the extractor filed it as `boundary` (correctly), and the flow
#: represented it as a `Validation` on the coupon field citing both segments
#: (also correctly, and more precisely than a flow-level rule would). The audit
#: scored it `not_represented` with `matched_kinds: []`, and the run failed with
#: the requirement sitting right there in the artifact.
#:
#: The guard is unchanged and is the reason this set is not simply widened to
#: everything: a behavioural finding must be carried by a claim that *states the
#: constraint*. A screen, an element, an action or a navigation edge that merely
#: cites the same turn still does not represent a payment rule — which is the
#: false positive this mapping exists to prevent.
_BEHAVIOURAL = frozenset({ClaimKind.RULE, ClaimKind.VALIDATION})
_STRUCTURAL = frozenset(
    {
        ClaimKind.SCREEN,
        ClaimKind.ELEMENT,
        ClaimKind.VALIDATION,
        ClaimKind.ACTION,
        ClaimKind.NAVIGATION,
        ClaimKind.RULE,
    }
)
CATEGORY_CLAIMS: Mapping[EvidenceCategory, frozenset[ClaimKind]] = {
    EvidenceCategory.SCREEN: _STRUCTURAL,
    EvidenceCategory.ELEMENT: _STRUCTURAL,
    EvidenceCategory.USER_ACTION: _STRUCTURAL,
    EvidenceCategory.NAVIGATION: _STRUCTURAL,
    EvidenceCategory.VALIDATION: frozenset(
        {ClaimKind.VALIDATION, ClaimKind.RULE, ClaimKind.ELEMENT}
    ),
    EvidenceCategory.BUSINESS_RULE: _BEHAVIOURAL,
    EvidenceCategory.ERROR_BEHAVIOR: _BEHAVIOURAL,
    EvidenceCategory.API_CONTRACT: _BEHAVIOURAL,
    EvidenceCategory.SECURITY: _BEHAVIOURAL,
    EvidenceCategory.PAYMENT_BEHAVIOR: _BEHAVIOURAL,
    # Behavioural, plus the edge a transition between screens can legitimately
    # be drawn as. Derived from `_BEHAVIOURAL` so it cannot drift from it.
    EvidenceCategory.STATE_TRANSITION: _BEHAVIOURAL | frozenset({ClaimKind.NAVIGATION}),
    # Behavioural, plus the edge an access gate can legitimately be drawn as,
    # on the same reasoning as `STATE_TRANSITION` above and derived from
    # `_BEHAVIOURAL` for the same reason. "An unverified user is sent to the
    # verification page before paying" is a constraint *and* a conditional edge;
    # a `NavigationEdge` carrying that condition states the constraint rather
    # than merely sharing a turn with it, which is the line this mapping draws.
    EvidenceCategory.AUTHORIZATION: _BEHAVIOURAL | frozenset({ClaimKind.NAVIGATION}),
    EvidenceCategory.CONCURRENCY: _BEHAVIOURAL,
    EvidenceCategory.ACCESSIBILITY: _BEHAVIOURAL,
    EvidenceCategory.BROWSER_SUPPORT: _BEHAVIOURAL,
    EvidenceCategory.DATA_BEHAVIOR: _BEHAVIOURAL,
    EvidenceCategory.BOUNDARY: _BEHAVIOURAL,
    EvidenceCategory.RECOVERY_BEHAVIOR: _BEHAVIOURAL,
    EvidenceCategory.AMBIGUITY: _BEHAVIOURAL,
    EvidenceCategory.OPEN_QUESTION: _BEHAVIOURAL,
}


#: The categories a navigation edge could represent, derived from
#: `CATEGORY_CLAIMS` rather than listed by hand — which is the whole point.
#:
#: The navigation stage used to be sent **every** finding. On a 150-segment
#: conversation that is ~180-200 findings re-rendered immediately after
#: synthesis had just consumed the same index, and the measured request was
#: 15,409-15,614 input tokens, the second largest call in the run. It was the
#: call that met Vertex's 429.
#:
#: Most of that payload could not have affected a single edge. A finding about
#: decimal arithmetic or an idempotent webhook is represented by a rule, and
#: `audit_coverage` would never accept a navigation edge as its representation
#: — so showing it to the stage that writes edges buys nothing.
#:
#: Deriving the set from `CATEGORY_CLAIMS` makes the filter exactly as wide as
#: the audit's own notion of what an edge can carry, which gives the invariant
#: that matters: **navigation is never asked to represent a finding it cannot
#: see, and the completeness gate can never demand an edge for a finding
#: navigation was not shown.** Hand-picking categories would break that the
#: first time either mapping changed; this cannot drift.
#:
#: It is also why the structural categories stay in. A movement the extractor
#: labelled `element` or `screen` — label drift is real and documented on
#: `CATEGORY_CLAIMS` — must still reach the stage that could draw it.
NAVIGATION_EVIDENCE_CATEGORIES: frozenset[EvidenceCategory] = frozenset(
    category for category, kinds in CATEGORY_CLAIMS.items() if ClaimKind.NAVIGATION in kinds
)


#: The claim kind each category *names*, used only for reporting. When a finding
#: is matched by some other kind, the audit counts it — so "the extractor said
#: navigation and the flow modelled an element" shows up in the metrics instead
#: of passing silently.
CATEGORY_PRIMARY_CLAIM: Mapping[EvidenceCategory, ClaimKind] = {
    EvidenceCategory.SCREEN: ClaimKind.SCREEN,
    EvidenceCategory.ELEMENT: ClaimKind.ELEMENT,
    EvidenceCategory.USER_ACTION: ClaimKind.ACTION,
    EvidenceCategory.NAVIGATION: ClaimKind.NAVIGATION,
    EvidenceCategory.VALIDATION: ClaimKind.VALIDATION,
}


class TranscriptEvidence(ContractModel):
    """One requirement-bearing statement the transcript carries.

    `source_refs` are the original `seg_...` IDs, never a chunk or paraphrase
    identifier: the whole point is that a claim in the final flow can be walked
    back to the turn that established it. `normalized_statement` is the
    extractor's own wording in the vocabulary of the source, which keeps a Tamil
    or Hinglish requirement readable without translating the evidence.
    """

    evidence_id: NonEmptyStr = Field(
        description="Stable within one extraction call; re-minted on merge."
    )
    category: EvidenceCategory
    standing: EvidenceStanding
    normalized_statement: NonEmptyStr = Field(
        description="The requirement in one sentence, in the source's own vocabulary."
    )
    source_refs: SourceRefs
    inference_reason: NonEmptyStr | None = Field(
        default=None,
        description="Required when any citation is inferred rather than stated.",
    )
    open_question: NonEmptyStr | None = Field(
        default=None,
        description="What remains unresolved, when the standing is unresolved.",
    )

    @property
    def segment_ids(self) -> frozenset[str]:
        return frozenset(ref.segment_id for ref in self.source_refs)

    @property
    def is_requirement_bearing(self) -> bool:
        return self.standing in REQUIREMENT_BEARING


class TranscriptEvidenceBatch(ContractModel):
    """One extraction call's answer: the evidence in its assigned chunk.

    Fixed shape with no array bounds, so the schema a provider sees never grows
    with the transcript — the property two provider rejections turned on. An
    empty list is a legitimate answer: a chunk of greetings carries no
    requirement, and forcing one would invent it.
    """

    evidence: list[TranscriptEvidence] = Field(default_factory=list)


class FlowAdditions(ContractModel):
    """A targeted repair's answer: what to add for unrepresented evidence.

    Additive on purpose. Regenerating the whole flow to recover one missed
    requirement risks losing the rest, so repair is asked for the gap only and
    `merge_additions` splices it in deterministically.
    """

    rules: list[Rule] = Field(default_factory=list)
    screens: list[Screen] = Field(default_factory=list)


@dataclass(frozen=True)
class TranscriptChunk:
    """One extraction unit: a run of segments, with its overlap recorded."""

    index: int
    segments: tuple[SourceSegment, ...]
    #: Segments repeated from the previous chunk, for conversational continuity.
    overlap: int = 0

    @property
    def segment_ids(self) -> tuple[str, ...]:
        return tuple(segment.segment_id for segment in self.segments)

    @property
    def own_segment_ids(self) -> tuple[str, ...]:
        """The segments this chunk is responsible for, overlap excluded."""
        return self.segment_ids[self.overlap :]


def chunk_segments(
    segments: Sequence[SourceSegment],
    *,
    max_chars: int = CHUNK_MAX_CHARS,
    max_segments: int = CHUNK_MAX_SEGMENTS,
    overlap: int = CHUNK_OVERLAP_SEGMENTS,
) -> list[TranscriptChunk]:
    """Split `segments` into bounded, overlapping extraction units.

    Deterministic and total: segments keep their order, every segment is in some
    chunk's `own_segment_ids` exactly once, and nothing is dropped however long
    the transcript or however large a single segment is. A chunk boundary never
    falls inside a segment, so a citation always names a segment the model saw
    whole.

    Bounded in **both** dimensions, because they bound different failures.
    `max_chars` bounds what the call must read; `max_segments` bounds how many
    statements it must answer about, which is what the output ceiling actually
    constrains — and a transcript of many short turns can exhaust the second
    while leaving the first untouched. Whichever bound a segment would breach
    closes the chunk.

    `max_segments` counts **every segment the call will see, overlap included**,
    because that is the batch the provider is actually asked about. Counting
    only a chunk's own segments made the effective batch `max_segments +
    overlap`, which is how a cap of 27 came to produce 30-segment calls.

    The size rule is the same at any scale — there is no branch on how many
    segments there are — so a 150-turn conversation and a 5,000-turn one are
    processed by the same code on the same terms.
    """
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    if max_segments < 1:
        raise ValueError(f"max_segments must be >= 1, got {max_segments}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    if not segments:
        return []

    chunks: list[TranscriptChunk] = []
    current: list[SourceSegment] = []
    budget = 0
    carried = 0

    def flush() -> None:
        nonlocal current, budget, carried
        if not current:
            return
        chunks.append(TranscriptChunk(index=len(chunks), segments=tuple(current), overlap=carried))
        tail = current[len(current) - overlap :] if overlap else []
        # The tail leads the next chunk, so its budget carries over with it.
        current = list(tail)
        carried = len(tail)
        budget = sum(len(segment.text) for segment in current)

    for segment in segments:
        size = len(segment.text)
        # `owned > 0` is "this chunk owns something already": a chunk is never
        # closed while it holds only carried-over overlap, so an oversized
        # segment still travels whole, no chunk is ever empty, and a
        # `max_segments` smaller than `overlap` cannot spin.
        owned = len(current) - carried
        if current and owned > 0 and (budget + size > max_chars or len(current) >= max_segments):
            flush()
        current.append(segment)
        budget += size

    # The final flush must not re-seed, so overlap is not applied to it.
    if current and len(current) > carried:
        chunks.append(TranscriptChunk(index=len(chunks), segments=tuple(current), overlap=carried))
    return chunks


class ScreenPatch(ContractModel):
    """Claims to add to a screen that **already exists** in the flow.

    A delta, not a screen, and that distinction is the whole reason this model
    exists. The representation stage used `Screen` for both jobs, which made a
    legitimate answer impossible to express: `Screen` carries
    `_check_internal_references`, so an action whose `element_id` names one of
    the screen's *existing* controls is rejected unless the patch also restates
    that control — while the prompt, correctly, asks for only what is new.

    A real run died exactly there. The model added an action triggered by an
    element that genuinely sits on the same screen, sent the screen with an
    empty `elements` list because it was adding no elements, and the fragment's
    own validator refused it.

    So ownership is not checked *here*. It is checked where it is decidable:
    against the screen the patch will be merged into, by
    `patch_ownership_problems`, and again by `Flow` on the merged artifact. What
    the schema does instead is make the wrong answer unrepresentable —
    `build_transcript_additions_model` pins each patch to one screen and narrows
    `element_id` to that screen's own controls.
    """

    screen_id: Identifier = Field(description="A screen that already exists in the flow.")
    elements: list[Element] = Field(default_factory=list)
    actions: list[Action] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)
    #: Optional: the screen being extended already carries its own citations,
    #: and `merge_additions` never overwrites them.
    source_refs: SourceRefs = Field(default_factory=list)


class TranscriptAdditions(ContractModel):
    """What one representation batch may add, split by what it is adding to.

    Two lists rather than one, because extending a screen and declaring a new
    screen are different operations with different correctness rules:

    * `screen_patches` name screens that exist. They are deltas, so an action
      may be triggered by a control the screen already has.
    * `new_screens` are whole `Screen`s and keep `Screen`'s own self-consistency
      rule: an action on a brand-new screen must name an element that same
      screen declares, because there is nothing else it could mean.

    One list could not carry both rules, and conflating them is what broke.
    """

    rules: list[Rule] = Field(default_factory=list, description="Rules spanning the whole flow.")
    screen_patches: list[ScreenPatch] = Field(
        default_factory=list, description="Claims added to screens that already exist."
    )
    new_screens: list[Screen] = Field(
        default_factory=list, description="Screens the flow does not have yet."
    )

    @property
    def screens(self) -> list[Screen | ScreenPatch]:
        """Patches then new screens, for `merge_additions`.

        `merge_additions` already routes on whether it knows the `screen_id`, so
        it does the right thing with either: a patch's ID is always one it knows
        and a new screen's never is.
        """
        return [*self.screen_patches, *self.new_screens]


def _patch_variant_name(screen_id: str, index: int) -> str:
    """A stable, unique class name for one screen's patch variant."""
    return f"PatchFor_{index}_{_UNSAFE_MODEL_CHARS.sub('_', screen_id)}"


def build_transcript_additions_model(flow: Flow) -> type[BaseModel]:
    """Additions whose actions can only be triggered by their own screen's controls.

    The same remedy as `build_transcript_navigation_model`, one stage over.
    There, an edge could name an action belonging to a different screen because
    the schema offered one pooled enum; here a patch could name an element
    belonging to a different screen for the same reason — `element_id` is just
    an `Identifier`, and nothing in the request said which IDs that screen owns.

    So one `oneOf` branch per existing screen, each pinning `screen_id` to a
    single value and narrowing `actions[].element_id` to the elements that
    screen declares — nullable, because an action need not be triggered by a
    control, and **null-only** for a screen that declares no elements, which is
    the strictly honest constraint. Pydantic discriminates on `screen_id`, so
    the model picks a screen and is then held to that screen's controls.
    Borrowing a sibling's element is not a thing the schema can say.

    `new_screens` is left as plain `Screen`: a screen the flow does not have yet
    is self-consistent by definition, and `Screen`'s own validator is the right
    rule for it.

    With no screens the flow could not have validated, so reaching here with an
    empty list is a caller bug.
    """
    if not flow.screens:
        raise ValueError("cannot build an additions schema with no declared screens")

    unique: dict[str, Screen] = {}
    for screen in flow.screens:
        unique.setdefault(screen.screen_id, screen)

    variants: list[type[BaseModel]] = []
    for index, (screen_id, screen) in enumerate(unique.items()):
        element_ids = [element.element_id for element in screen.elements]
        trigger: Any = (
            Literal[tuple(element_ids)] | None  # type: ignore[valid-type]
            if element_ids
            else None
        )
        scoped_action = create_model(
            f"{_patch_variant_name(screen_id, index)}_Action",
            __base__=Action,
            element_id=(trigger, None),
        )
        variants.append(
            create_model(
                _patch_variant_name(screen_id, index),
                __base__=ScreenPatch,
                screen_id=(Literal[screen_id], ...),  # type: ignore[valid-type]
                actions=(list[scoped_action], Field(default_factory=list)),  # type: ignore[valid-type]
            )
        )

    if len(variants) == 1:
        # A discriminated union needs two members; one screen needs no
        # discrimination, and the single variant already pins everything.
        patch: Any = variants[0]
    else:
        patch = Annotated[
            Union[tuple(variants)],  # noqa: UP007 - a tuple here is a union, not a tuple type
            Field(discriminator="screen_id"),
        ]

    return create_model(
        "ScreenScopedTranscriptAdditions",
        __base__=TranscriptAdditions,
        screen_patches=(list[patch], Field(default_factory=list)),  # type: ignore[valid-type]
    )


def patch_ownership_problems(flow: Flow, additions: TranscriptAdditions) -> list[str]:
    """Patch actions whose `element_id` their screen will not own after merging.

    The deterministic second defence behind the schema, and the place the
    ownership rule is actually decidable: a patch action may be triggered by a
    control the screen already has **or** by one the same patch declares, and
    neither is visible from the patch alone.

    Reports; never repairs. A wrong `element_id` is not guessed at, remapped to
    a similarly-named control, or quietly nulled — any of those would invent a
    relationship the conversation never described. The caller rejects the batch.

    A patch naming a screen the flow does not have is reported too: `Screen`'s
    self-consistency rule would not be applied to it, so it must not travel as
    a patch.
    """
    screens = {screen.screen_id: screen for screen in flow.screens}
    problems: list[str] = []

    for index, patch in enumerate(additions.screen_patches):
        existing = screens.get(patch.screen_id)
        if existing is None:
            problems.append(
                f"screen_patches[{index}].screen_id {patch.screen_id!r} is not a screen "
                "in the flow; a screen the flow does not have belongs in new_screens"
            )
            continue
        owned = {element.element_id for element in existing.elements}
        owned |= {element.element_id for element in patch.elements}
        for action_index, action in enumerate(patch.actions):
            if action.element_id is None or action.element_id in owned:
                continue
            problems.append(
                f"screen_patches[{index}].actions[{action_index}].element_id "
                f"{action.element_id!r} is not an element of screen "
                f"{patch.screen_id!r}, and the patch does not add it"
            )
    return problems


#: Template for the reason a derived screen citation carries. Deterministic and
#: self-describing: it names the descendant claim the citation came from, so a
#: reviewer reading the artifact can see that the flow did not assert this
#: itself and can check the derivation by hand. No transcript text, no language.
_DERIVED_SCREEN_REASON = (
    "Derived: this screen contains {kind} {identifier!r}, which cites this segment. "
    "The screen must exist for that claim to be about anything."
)


def _descendant_refs(screen: Screen) -> list[tuple[SourceRef, str, str]]:
    """Every citation inside `screen`, with the claim it belongs to.

    Only the screen's own subtree: its elements, those elements' validations,
    its actions and its screen-scoped rules. Never another screen's claims,
    never flow-level rules, never navigation — see `attributed_screens`.
    """
    found: list[tuple[SourceRef, str, str]] = []
    for element in screen.elements:
        for ref in element.source_refs:
            found.append((ref, "element", element.element_id))
        for validation in element.validations:
            for ref in validation.source_refs:
                found.append((ref, "validation on element", element.element_id))
    for action in screen.actions:
        for ref in action.source_refs:
            found.append((ref, "action", action.action_id))
    for rule in screen.rules:
        for ref in rule.source_refs:
            found.append((ref, "rule", rule.rule_id))
    return found


def attributed_screens(screens: Sequence[Screen]) -> list[Screen]:
    """Give a screen with no citations the ones its own descendants carry.

    A real 150-segment run was rejected at the final gate with ten
    `missing_refs` problems, every one of them a screen: the synthesis call
    cited `screens[0]` and then cited every element and every rule it produced
    while leaving the other ten screens' `source_refs` empty. The prompt
    already forbids that in so many words — shared rule 2, *"every screen,
    element, action, rule, navigation edge and validation must carry at least
    one entry in its `source_refs`. An item with an empty `source_refs` list
    will be rejected"* — and the model followed it 49 times out of 60. Asking
    more firmly is not a mechanism, and the schema cannot carry the constraint
    either: array-length bounds are stripped from what the model sees, because
    schema-constrained decoding rejects the request outright when it sees one.

    So the citation is **derived** rather than asked for again. It is already
    present and already in scope: a screen holding an element cited to
    `seg_x` is attested by `seg_x`, because the element cannot be on a screen
    that nothing described. That is an entailment of the artifact's own
    structure, not a judgement about the application, which is what makes it
    safe to do deterministically.

    The rules this keeps, all of them load-bearing:

    * **Only a screen with no citations at all is touched.** An existing
      `source_refs` list is never extended, reordered or overwritten, so the
      model's own attribution always wins.
    * **Only the screen's own subtree is read.** A sibling screen's citations
      are never borrowed, so two screens cannot come to share an attribution
      they never earned.
    * **Nothing is invented.** Every derived reference is a `segment_id` that
      a child claim already cites, so the scope check that follows is not
      being worked around — an out-of-scope child citation still fails it.
    * **The derived reference is `inferred`, with a reason.** It is not the
      model's explicit claim and must not be recorded as one; the reason names
      the descendant it came from, so the derivation is auditable.
    * **A screen with no traceable descendants is left alone**, and the
      validator rejects the flow exactly as before. This closes a hole in
      attribution; it does not make a screen out of nothing.

    Deduplicated by `segment_id`, first occurrence winning, in traversal order
    — so the same draft always yields the same artifact.
    """
    attributed: list[Screen] = []
    for screen in screens:
        if screen.source_refs:
            attributed.append(screen)
            continue

        derived: list[SourceRef] = []
        seen: set[str] = set()
        for ref, kind, identifier in _descendant_refs(screen):
            if ref.segment_id in seen:
                continue
            seen.add(ref.segment_id)
            derived.append(
                SourceRef(
                    segment_id=ref.segment_id,
                    confidence=SourceConfidence.INFERRED,
                    inference_reason=_DERIVED_SCREEN_REASON.format(
                        kind=kind, identifier=identifier
                    ),
                )
            )
        if not derived:
            # Nothing in this screen cites anything. There is no honest
            # attribution to derive, so the gate must still refuse it.
            attributed.append(screen)
            continue
        attributed.append(screen.model_copy(update={"source_refs": derived}))
    return attributed


def attribute_screens(flow: Flow) -> Flow:
    """`attributed_screens` over a whole flow, re-validated.

    Rebuilt through `Flow`, not copied, so every cross-reference rule the
    contract carries is enforced on the result exactly as on a generated one —
    the same choice `merge_additions` makes for the same reason.
    """
    return Flow.model_validate(
        {
            **flow.model_dump(mode="json"),
            "screens": [
                screen.model_dump(mode="json") for screen in attributed_screens(flow.screens)
            ],
        }
    )


def navigation_evidence(
    evidence: Sequence[TranscriptEvidence],
) -> list[TranscriptEvidence]:
    """The findings an edge could represent, in the input's own order.

    What the navigation stage is shown, instead of the whole index. Omitting a
    finding here is **not** discarding it: every finding is still carried by
    the merged evidence set, still synthesised into the flow, still audited for
    coverage and still repairable. It is left out of *this prompt* because
    another stage owns it — see `NAVIGATION_EVIDENCE_CATEGORIES` for why the
    boundary is drawn from `CATEGORY_CLAIMS` and not by hand.

    Order-preserving and total within the retained categories, so the prompt a
    given evidence set produces is the same on every run. Nothing is renamed,
    re-cited or re-standinged: the items are the same objects, carrying their
    own `evidence_id`, `source_refs`, standing and inference semantics.
    """
    return [item for item in evidence if item.category in NAVIGATION_EVIDENCE_CATEGORIES]


def batch_evidence(
    evidence: Sequence[TranscriptEvidence],
    *,
    max_items: int = EVIDENCE_BATCH_MAX_ITEMS,
) -> list[tuple[TranscriptEvidence, ...]]:
    """Split findings into bounded batches, in order and without loss.

    The representation stage's counterpart to `chunk_segments`. Deterministic
    and total for the same reason: the batches concatenate back to exactly the
    input, in the input's order, so a requirement cannot be dropped by the act
    of dividing the work and a re-run divides it the same way.

    No overlap, unlike `chunk_segments`. Overlap exists there because a
    requirement can be *established* across a boundary and has to be readable
    from both sides. A finding is already a whole requirement carrying its own
    citations, so a batch boundary cannot split one.
    """
    if max_items < 1:
        raise ValueError(f"max_items must be >= 1, got {max_items}")
    return [
        tuple(evidence[start : start + max_items]) for start in range(0, len(evidence), max_items)
    ]


def defective_findings(
    batch: TranscriptEvidenceBatch, defective_ids: Iterable[str]
) -> list[TranscriptEvidence]:
    """The findings a citation check rejected, in the batch's own order."""
    wanted = set(defective_ids)
    return [item for item in batch.evidence if item.evidence_id in wanted]


def splice_repaired_evidence(
    accepted: TranscriptEvidenceBatch,
    repaired: TranscriptEvidenceBatch,
    *,
    defective_ids: Iterable[str],
) -> TranscriptEvidenceBatch:
    """Replace only the defective findings, keeping every other one untouched.

    The counterpart to a targeted repair. A chunk's extraction may be rejected
    over a handful of defective findings — three missing `inference_reason`
    fields in the failure this exists for — and regenerating the whole batch to
    fix them costs a second full-price call *and* puts every correct finding at
    risk of coming back different. So the repair is asked for the defective ids
    only and the answer is spliced in here.

    Conservative by construction:

    * a finding that was **not** defective is carried over as the same object,
      so its statement, standing, citations, inferred flags and
      `inference_reason` are preserved exactly — nothing is re-serialised, so
      there is nothing for a round-trip to change;
    * a replacement is accepted **only** for an id that was actually defective,
      so a repair cannot smuggle in extra findings or quietly rewrite a correct
      one;
    * a defective id the repair does not return keeps its original, defective
      finding. That is deliberate: the caller re-runs the same citation check on
      the spliced batch, so an unfixed finding fails again and loudly rather
      than disappearing;
    * order is the accepted batch's order, so the result is deterministic.

    No language is read and no text is compared — matching is by `evidence_id`
    alone, so this behaves identically on English, Hinglish and Tamil input.
    """
    wanted = set(defective_ids)
    replacements = {
        item.evidence_id: item for item in repaired.evidence if item.evidence_id in wanted
    }
    return TranscriptEvidenceBatch(
        evidence=[
            replacements.get(item.evidence_id, item) if item.evidence_id in wanted else item
            for item in accepted.evidence
        ]
    )


def segments_for_second_look(
    chunk: TranscriptChunk, evidence: Iterable[TranscriptEvidence]
) -> tuple[SourceSegment, ...]:
    """The chunk's own segments a *selective* first reading passed over.

    One extraction call reads a whole chunk, and under that load a model will
    engage with most of it and silently skip the rest — typically a segment
    whose topic a neighbour already covered, which is how a real conversation
    loses a subordinate clause ("X can still be chosen, but Y decides") or a
    trailing detail in a paragraph that holds several speaker turns. The first
    call reported findings, the citation check passed, and the skipped segment
    left no trace: there was nothing to notice it by.

    This is that notice, and it is pure set arithmetic over segment IDs — no
    word, phrase or language is matched, so it behaves identically on English,
    Hinglish and Tamil input.

    The result is deliberately empty unless the skipping was *selective*:

    * nothing passed over — there is nothing to look at again;
    * **everything** passed over — the call read exactly these segments under
      these instructions and judged the whole stretch to carry nothing. That is
      a legitimate answer for a stretch of greetings, and re-asking the same
      question about the same segments is a verbatim repeat, not a second look.

    So only a chunk the model engaged with and then left holes in is reported,
    which is the shape of the failure and keeps a pure-filler chunk free.
    """
    cited = {segment_id for item in evidence for segment_id in item.segment_ids}
    own = set(chunk.own_segment_ids)
    passed_over = tuple(segment for segment in chunk.segments if segment.segment_id in own - cited)
    if not passed_over or len(passed_over) == len(own):
        return ()
    return passed_over


def _dedup_key(text: str) -> str:
    """A comparison key for semantically equal wording, in any script.

    Unicode-normalised, case-folded, stripped of everything that is not a word
    character, and whitespace-collapsed. No language is privileged: `\\w` under
    `re.UNICODE` covers Latin, Devanagari and Tamil alike, so "Phone is
    mandatory." and "phone is mandatory" collapse without a word list.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", folded, flags=re.UNICODE))


def merge_evidence(batches: Iterable[TranscriptEvidenceBatch]) -> list[TranscriptEvidence]:
    """Collapse the chunks' answers into one deterministic evidence set.

    Two items merge only when their category, standing *and* normalised wording
    all match. That is what keeps a contradiction a contradiction: the same
    sentence confirmed in one turn and left open in another stays two items,
    both carrying their own citations, so the flow is never handed a single
    confident statement assembled out of disagreement.

    A merge is a union of `source_refs`, never a choice between them — a
    requirement restated three times ends up with all three citations, which is
    how overlap pays for itself. Order is the order of first appearance, and
    `evidence_id` is re-minted from the position so the result does not depend
    on what the extractor happened to name things.
    """
    merged: dict[tuple[str, str, str], dict[str, Any]] = {}

    for batch in batches:
        for item in batch.evidence:
            key = (item.category.value, item.standing.value, _dedup_key(item.normalized_statement))
            existing = merged.get(key)
            if existing is None:
                merged[key] = {
                    "item": item,
                    "refs": list(item.source_refs),
                    "seen": item.segment_ids,
                }
                continue
            # Union by segment, keeping the first citation of each so a
            # duplicate cannot downgrade an explicit reference to an inferred one.
            #
            # **A dropped duplicate still contributes its stage history.** The
            # same citation can be asserted by the first look and again by the
            # second look, and dropping the later object wholesale lost the fact
            # that the second look had found it too - which is exactly the kind
            # of thing `asserted_by` exists to record. Only the history is
            # merged: `confidence` and `inference_reason` stay the first
            # citation's, because those are claims about the evidence and the
            # first one wins by design.
            for ref in item.source_refs:
                if ref.segment_id not in existing["seen"]:
                    existing["refs"].append(ref)
                    existing["seen"] = existing["seen"] | {ref.segment_id}
                    continue
                for index, kept in enumerate(existing["refs"]):
                    if kept.segment_id != ref.segment_id:
                        continue
                    merged_stages = list(kept.asserted_by)
                    for stage in ref.asserted_by:
                        if stage not in merged_stages:
                            merged_stages.append(stage)
                    if merged_stages != list(kept.asserted_by):
                        existing["refs"][index] = kept.model_copy(
                            update={"asserted_by": merged_stages}
                        )
                    break
            if existing["item"].inference_reason is None and item.inference_reason is not None:
                existing["item"] = existing["item"].model_copy(
                    update={"inference_reason": item.inference_reason}
                )
            if existing["item"].open_question is None and item.open_question is not None:
                existing["item"] = existing["item"].model_copy(
                    update={"open_question": item.open_question}
                )

    return [
        entry["item"].model_copy(
            update={
                "evidence_id": f"ev_{position:04d}",
                "source_refs": sorted(entry["refs"], key=lambda ref: ref.segment_id),
            }
        )
        for position, entry in enumerate(merged.values())
    ]


class CoverageState(StrEnum):
    """What the audit concluded about one evidence item."""

    REPRESENTED = "represented"
    REPRESENTED_AS_AMBIGUITY = "represented_as_ambiguity"
    NOT_REPRESENTED = "not_represented"


@dataclass(frozen=True)
class CoverageVerdict:
    """One evidence item's standing against the reconstructed flow."""

    evidence_id: str
    category: EvidenceCategory
    standing: EvidenceStanding
    state: CoverageState
    statement: str
    segment_ids: tuple[str, ...]
    #: The claim kinds that actually cite this finding's segments, in a stable
    #: order. Reporting only — the verdict is `state`. It is what makes a
    #: category/modelling disagreement visible.
    matched_kinds: tuple[ClaimKind, ...] = ()

    @property
    def matched_by_other_kind(self) -> bool:
        """Whether nothing of this category's *own* kind represents it.

        True when the finding is represented, but by some other structural kind
        — the extractor said one thing and the flow modelled another. Honest and
        accepted, and worth counting.
        """
        if self.state is CoverageState.NOT_REPRESENTED or not self.matched_kinds:
            return False
        primary = CATEGORY_PRIMARY_CLAIM.get(self.category)
        if primary is None:
            return False
        return primary not in self.matched_kinds

    def to_dict(self) -> dict[str, Any]:
        """The verdict as stored in `processing_runs.input_summary` and errors.

        `statement` is included deliberately. Without it an operator reading a
        completeness failure sees a category and two segment IDs and cannot tell
        what the requirement *was* — which twice sent an investigation after the
        wrong segments. The statement is the extractor's own one-sentence
        summary, already derived from the source, so nothing new is exposed.
        """
        return {
            "evidence_id": self.evidence_id,
            "category": self.category.value,
            "standing": self.standing.value,
            "state": self.state.value,
            "statement": self.statement,
            "segment_ids": list(self.segment_ids),
            "matched_kinds": [kind.value for kind in self.matched_kinds],
        }


@dataclass(frozen=True)
class CoverageReport:
    """Whether the flow accounts for every requirement the transcript carried."""

    verdicts: tuple[CoverageVerdict, ...]
    #: Segments some evidence item cites, i.e. the requirement-bearing ones.
    requirement_bearing_segments: frozenset[str]
    total_segments: int

    @property
    def unrepresented(self) -> tuple[CoverageVerdict, ...]:
        """Requirement-bearing evidence the flow does not account for."""
        return tuple(
            verdict
            for verdict in self.verdicts
            if verdict.state is CoverageState.NOT_REPRESENTED
            and verdict.standing in REQUIREMENT_BEARING
        )

    @property
    def ok(self) -> bool:
        return not self.unrepresented

    @property
    def navigation_represented_structurally(self) -> tuple[CoverageVerdict, ...]:
        """Confirmed navigation findings carried by something other than an edge.

        `CATEGORY_CLAIMS[NAVIGATION]` is the whole structural set, so a
        confirmed navigation finding counts as represented when any structural
        claim cites its segments — a screen will do, with the flow holding no
        edges at all. That is deliberate and must stay: the category is the
        extractor's guess, and tightening it rejected a real run whose
        `navigation`-labelled finding was the coupon *control* (see
        `tests/test_flow_transcript_coverage.py`). A page size labelled
        `navigation` has no edge to draw either.

        So this is **advisory and nothing else**. It changes no verdict, no
        state and no `ok`; it names the substitutions so a reviewer can look,
        because some of them are a missing edge and some are a mislabelled
        finding and only a human can tell which.

        Scoped to `CONFIRMED`: an `unresolved` navigation finding carried as a
        screen is the honest representation, not a substitution worth flagging.
        Derived entirely from the structured category and the matched claim
        kinds — no statement is read to infer whether a finding is "really"
        about navigation.
        """
        return tuple(
            verdict
            for verdict in self.verdicts
            if verdict.category is EvidenceCategory.NAVIGATION
            and verdict.standing is EvidenceStanding.CONFIRMED
            and verdict.state is not CoverageState.NOT_REPRESENTED
            and ClaimKind.NAVIGATION not in verdict.matched_kinds
        )

    def to_metrics(self, *, limit: int = 50) -> dict[str, Any]:
        """Optional audit metrics, for `processing_runs.input_summary`.

        Reported *alongside* the existing traceability fields, never instead of
        them: a transcript's completeness is about requirements, while
        traceability remains about citations. Deliberately not a
        cited-over-total ratio — in a conversation that number is mostly
        greetings.
        """
        states = [verdict.state for verdict in self.verdicts]
        requirement_bearing = [v for v in self.verdicts if v.standing in REQUIREMENT_BEARING]
        represented_segments = {
            segment_id
            for verdict in requirement_bearing
            if verdict.state is not CoverageState.NOT_REPRESENTED
            for segment_id in verdict.segment_ids
        }
        return {
            "evidence_unit_count": len(self.verdicts),
            "evidence_units_with_refs": sum(1 for v in self.verdicts if v.segment_ids),
            "requirement_bearing_evidence_count": len(requirement_bearing),
            "represented_evidence_unit_count": sum(
                1 for state in states if state is not CoverageState.NOT_REPRESENTED
            ),
            "represented_as_ambiguity_count": sum(
                1 for state in states if state is CoverageState.REPRESENTED_AS_AMBIGUITY
            ),
            # Findings the flow modelled as a different structural kind than the
            # extractor's category named. Accepted, and counted so a drift in
            # classification quality is visible instead of silent.
            "represented_by_another_claim_kind_count": sum(
                1 for v in self.verdicts if v.matched_by_other_kind
            ),
            "unresolved_evidence_unit_count": len(self.unrepresented),
            "requirement_bearing_segment_count": len(self.requirement_bearing_segments),
            # How much of what mattered the flow actually carried. This name
            # previously reported requirement-bearing-over-*total* segments,
            # which is a fact about the transcript and not about the flow: a run
            # whose flow represented 52 of 132 requirement-bearing segments
            # reported 0.88, and the triage of a real failure read that as 88%
            # covered. The share of the transcript that bears requirements is
            # still reported, under a name that says so.
            "represented_requirement_bearing_segment_count": len(represented_segments),
            "requirement_bearing_segment_coverage": _ratio(
                len(represented_segments), len(self.requirement_bearing_segments)
            ),
            "requirement_bearing_segment_share": _ratio(
                len(self.requirement_bearing_segments), self.total_segments
            ),
            "represented_requirement_bearing_evidence_share": _ratio(
                sum(1 for v in requirement_bearing if v.state is not CoverageState.NOT_REPRESENTED),
                len(requirement_bearing),
            ),
            "evidence_by_category": _counted(v.category.value for v in self.verdicts),
            "evidence_by_standing": _counted(v.standing.value for v in self.verdicts),
            "unrepresented_evidence": [v.to_dict() for v in self.unrepresented[:limit]],
            # Advisory, and named as exactly what it measures: a confirmed
            # navigation-category finding the flow carried with some other
            # structural claim rather than with an edge. Some of these are a
            # missing transition and some are a mislabelled finding — the
            # coupon control and the page-size rule are the documented second
            # kind — so this counts them for a reviewer and judges none of
            # them. It is reported beside `ok`, never inside it.
            "navigation_represented_structurally_not_by_edge_count": len(
                self.navigation_represented_structurally
            ),
            "navigation_represented_structurally_not_by_edge": [
                verdict.to_dict() for verdict in self.navigation_represented_structurally[:limit]
            ],
        }


def _ratio(part: int, whole: int) -> float:
    """`part / whole`, rounded, with an empty whole reported as 0.0."""
    return round(part / whole, 4) if whole else 0.0


def _counted(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def claim_citations(flow: Flow) -> dict[ClaimKind, set[str]]:
    """Segments cited by each kind of claim in `flow`.

    The audit's only view of the flow, and deliberately a shallow one: it reads
    the shape of the artifact and the IDs it cites, never its prose. That is
    what lets one implementation judge an English, Hinglish or Tamil
    reconstruction identically.
    """
    cited: dict[ClaimKind, set[str]] = {kind: set() for kind in ClaimKind}

    def add(kind: ClaimKind, refs: Iterable[Any]) -> None:
        cited[kind].update(ref.segment_id for ref in refs)

    for rule in flow.rules:
        add(ClaimKind.RULE, rule.source_refs)
    for edge in flow.navigation:
        add(ClaimKind.NAVIGATION, edge.source_refs)
    for screen in flow.screens:
        add(ClaimKind.SCREEN, screen.source_refs)
        for rule in screen.rules:
            add(ClaimKind.RULE, rule.source_refs)
        for element in screen.elements:
            add(ClaimKind.ELEMENT, element.source_refs)
            for validation in element.validations:
                add(ClaimKind.VALIDATION, validation.source_refs)
        for action in screen.actions:
            add(ClaimKind.ACTION, action.source_refs)
    return cited


def audit_coverage(
    flow: Flow, evidence: Sequence[TranscriptEvidence], *, total_segments: int
) -> CoverageReport:
    """Classify every evidence item against the reconstructed flow.

    An item is represented when some claim *of a shape that could carry it*
    cites at least one of its segments. Both halves matter: citation alone would
    let a screen stand in for a payment rule that happens to share a turn, which
    is the false "covered" the design has to avoid; and comparing prose would
    make the audit language-dependent, which it must not be.

    An item in an open category counts as `represented_as_ambiguity` — the flow
    carrying it as an unresolved statement is the honest representation, and
    inventing a confirmed rule for it would be worse than leaving it out.

    What this proves is evidential linkage, not semantic equivalence. It cannot
    tell that a rule citing the right turn says the right thing; that is what
    the golden tests and human review are for. It can tell that a requirement
    was never carried across at all, which is the failure that went unnoticed.
    """
    cited = claim_citations(flow)
    verdicts: list[CoverageVerdict] = []
    requirement_segments: set[str] = set()

    for item in evidence:
        segments = item.segment_ids
        if item.is_requirement_bearing:
            requirement_segments |= segments

        acceptable = CATEGORY_CLAIMS.get(item.category, _BEHAVIOURAL)
        # Every accepted kind that cites this finding, not just the first, so a
        # category/modelling disagreement can be reported rather than guessed at.
        matched = tuple(kind for kind in ClaimKind if kind in acceptable and segments & cited[kind])
        if matched:
            state = (
                CoverageState.REPRESENTED_AS_AMBIGUITY
                if item.category in OPEN_CATEGORIES
                else CoverageState.REPRESENTED
            )
        else:
            state = CoverageState.NOT_REPRESENTED

        verdicts.append(
            CoverageVerdict(
                evidence_id=item.evidence_id,
                category=item.category,
                standing=item.standing,
                state=state,
                statement=item.normalized_statement,
                segment_ids=tuple(sorted(segments)),
                matched_kinds=matched,
            )
        )

    return CoverageReport(
        verdicts=tuple(verdicts),
        requirement_bearing_segments=frozenset(requirement_segments),
        total_segments=total_segments,
    )


#: One edge's behavioural identity: where it goes from, where it goes to, what
#: triggers it, and under what condition. Source refs are deliberately *not*
#: part of it — two sources citing the same transition differently are
#: describing one edge, not two.
def _edge_identity(edge: NavigationEdge) -> tuple[str, str, str | None, str | None]:
    return (edge.from_screen_id, edge.to_screen_id, edge.action_id, edge.condition)


def navigation_conflicts(
    existing: Sequence[NavigationEdge], incoming: Sequence[NavigationEdge]
) -> list[str]:
    """Incoming edges that contradict an existing one, described for a human.

    A conflict is narrower than "looks similar", because the wrong definition
    would fail correct work. Two edges between the same pair of screens
    triggered by *different* actions are both real — "Save" and "Cancel" can
    legitimately both lead home — so that is not a conflict and the edge is
    added. What cannot both be true is one trigger with two different guards:
    the same `from`, `to` and `action_id` carrying a different `condition` is
    two sources disagreeing about when the transition happens, and nothing in
    the artifact can decide which is right.

    Returns descriptions rather than raising, so the caller owns the policy and
    this stays a pure function the tests can drive directly.
    """
    by_trigger: dict[tuple[str, str, str | None], NavigationEdge] = {
        (edge.from_screen_id, edge.to_screen_id, edge.action_id): edge for edge in existing
    }
    conflicts: list[str] = []
    for edge in incoming:
        trigger = (edge.from_screen_id, edge.to_screen_id, edge.action_id)
        current = by_trigger.get(trigger)
        if current is None or current.condition == edge.condition:
            continue
        conflicts.append(
            f"{edge.from_screen_id} -> {edge.to_screen_id} "
            f"(action {edge.action_id or 'none'}): the reconstruction states "
            f"condition {current.condition!r} and the transcript states "
            f"{edge.condition!r}"
        )
    return conflicts


def merge_navigation(flow: Flow, incoming: Sequence[NavigationEdge]) -> Flow:
    """Add `incoming` edges to `flow`, additively and deterministically.

    The same policy `merge_additions` applies to screens and rules, applied to
    edges: an edge the flow already has is skipped rather than rewritten,
    nothing already present is removed or reordered, and the new ones are
    appended in the order they arrived. So the reconstruction keeps whatever it
    established and the transcript can only add transitions it left out.

    Identity is behavioural (`_edge_identity`), so re-stating an edge the flow
    already has — even with different citations — changes nothing. Callers are
    expected to have checked `navigation_conflicts` first; this function
    deliberately does not, because skipping a contradiction silently is the one
    thing the merge must not do on its own.

    Returns a re-validated `Flow`, so every cross-reference rule the contract
    carries — including the per-screen `action_id` rule — is enforced on the
    spliced result exactly as on a generated one.
    """
    known = {_edge_identity(edge) for edge in flow.navigation}
    added = [edge for edge in incoming if _edge_identity(edge) not in known]
    if not added:
        return flow
    return Flow.model_validate(
        flow.model_copy(update={"navigation": [*flow.navigation, *added]}).model_dump()
    )


def merge_additions(flow: Flow, additions: "FlowAdditions | TranscriptAdditions") -> Flow:
    """Splice a targeted repair's output into `flow`, additively.

    Deterministic and conservative: a rule whose `rule_id` already exists is
    skipped rather than overwritten, a screen that already exists gains only the
    elements and actions it does not have, and nothing is reordered or removed.
    The repair can therefore only ever add representation, which is what makes
    re-running the audit after it meaningful.

    Returns a re-validated `Flow`, so every cross-reference rule the contract
    carries is enforced on the spliced result exactly as on a generated one.
    """
    screens = {screen.screen_id: screen for screen in flow.screens}
    ordered = list(flow.screens)

    for incoming in additions.screens:
        existing = screens.get(incoming.screen_id)
        if existing is None:
            screens[incoming.screen_id] = incoming
            ordered.append(incoming)
            continue
        known_elements = {element.element_id for element in existing.elements}
        known_actions = {action.action_id for action in existing.actions}
        known_rules = {rule.rule_id for rule in existing.rules}
        updated = existing.model_copy(
            update={
                "elements": [
                    *existing.elements,
                    *(e for e in incoming.elements if e.element_id not in known_elements),
                ],
                "actions": [
                    *existing.actions,
                    *(a for a in incoming.actions if a.action_id not in known_actions),
                ],
                "rules": [
                    *existing.rules,
                    *(r for r in incoming.rules if r.rule_id not in known_rules),
                ],
            }
        )
        screens[incoming.screen_id] = updated
        ordered[ordered.index(existing)] = updated

    known_rule_ids = {rule.rule_id for rule in flow.rules} | {
        rule.rule_id for screen in ordered for rule in screen.rules
    }
    rules = [*flow.rules, *(r for r in additions.rules if r.rule_id not in known_rule_ids)]

    return Flow.model_validate(
        flow.model_copy(update={"screens": ordered, "rules": rules}).model_dump()
    )


def evidence_segment_ids(evidence: Iterable[TranscriptEvidence]) -> frozenset[str]:
    """Every segment any evidence item cites."""
    return frozenset(segment_id for item in evidence for segment_id in item.segment_ids)


class ExplicitRef(SourceRef):
    """A citation whose segment states the claim in its own words.

    `inference_reason` is typed `None`, so the schema itself forbids a reason on
    an explicit citation — the rule `SourceRef._reason_only_when_inferred`
    checks after the fact.
    """

    confidence: Literal[SourceConfidence.EXPLICIT]
    inference_reason: None = None
    supporting_quote: NonEmptyStr | None = Field(
        default=None,
        description=(
            "OPTIONAL. The exact words from THIS segment that support the "
            "finding, copied character for character. Leave it out unless the "
            "words really appear in this segment: it is checked against the "
            "stored text and a quotation that cannot be found, or that appears "
            "more than once, is discarded. Never paraphrase, translate, "
            "summarise or join text across segments to fill it. Keep it short - "
            "the clause that carries the requirement, not the whole turn."
        ),
    )


class InferredRef(SourceRef):
    """A citation the claim was *derived* from, which must say why.

    `inference_reason` is required and non-empty here, which is the half of the
    contract the base `SourceRef` cannot express: its validator enforces only
    the converse — that a reason is not *allowed* unless the citation is
    inferred — so `{"confidence": "inferred", "inference_reason": null}`
    validates against `SourceRef` perfectly well.

    That asymmetry is exactly what a real run produced. Two findings cited a
    question in one segment as inferred support for the answer in the next,
    which is a correct inference and was correctly justified *on the citation* —
    and the extraction check was reading a different field. Making the reason
    mandatory here means the shape the check wants is the only shape the
    provider can emit.
    """

    confidence: Literal[SourceConfidence.INFERRED]
    inference_reason: NonEmptyStr
    supporting_quote: NonEmptyStr | None = Field(
        default=None,
        description=(
            "OPTIONAL. The exact words from THIS segment that support the "
            "finding, copied character for character. Leave it out unless the "
            "words really appear in this segment: it is checked against the "
            "stored text and a quotation that cannot be found, or that appears "
            "more than once, is discarded. Never paraphrase, translate, "
            "summarise or join text across segments to fill it. Keep it short - "
            "the clause that carries the requirement, not the whole turn."
        ),
    )


#: One citation, as a closed choice between the two legal shapes. Pydantic
#: renders it as `oneOf` over two branches whose `confidence` is a one-value
#: enum and whose `required` list differs — which is how "a reason is mandatory
#: *if and only if* this citation is inferred" becomes expressible in a JSON
#: schema at all. Plain `if`/`then` is not in the subset Gemini accepts; a
#: discriminated union is.
DeclaredSourceRef = Annotated[ExplicitRef | InferredRef, Field(discriminator="confidence")]


class DeclaredTranscriptEvidence(TranscriptEvidence):
    """`TranscriptEvidence` with its citations narrowed to the two legal shapes."""

    source_refs: list[DeclaredSourceRef] = Field(default_factory=list)


class DeclaredTranscriptEvidenceBatch(TranscriptEvidenceBatch):
    """What the extraction call is actually asked for.

    A subclass, so `isinstance` against `TranscriptEvidenceBatch` still holds
    and the service's shared `_validated_output` check is unchanged. The
    narrowing never reaches storage: the service re-validates the answer as the
    plain `TranscriptEvidenceBatch` immediately, exactly as the navigation stage
    re-validates its edges as plain `NavigationEdge`s.
    """

    evidence: list[DeclaredTranscriptEvidence] = Field(default_factory=list)


#: The screen-scoped navigation schema now lives in `app.flow.staged`, beside
#: the flat `build_navigation_model` it supersedes. It moved because it stopped
#: being transcript-only: the same class of failure it was built for — an edge
#: citing an action declared on another screen — then happened on a prose
#: reconstruction, so the generic staged path needs it too, and the generic path
#: must not import from this specialization. Re-exported under its original
#: name because that is what this module's callers and tests already say.
build_transcript_navigation_model = build_scoped_navigation_model


def build_evidence_model(segment_ids: Sequence[str] = ()) -> type[BaseModel]:
    """The extraction schema: citations narrowed so an unjustified inference cannot be sent.

    The one constraint worth expressing at the provider, and the one the base
    contract cannot: a citation marked `inferred` must carry an
    `inference_reason`. `SourceRef` enforces only the converse, so the schema
    Gemini used to receive said `inference_reason: string | null` with
    `required: [segment_id, confidence]` — every unjustified inference was a
    legal answer, and the rule lived only in validators that run after the call
    is paid for.

    `DeclaredSourceRef` fixes that by construction. The `oneOf` it renders to
    puts `inference_reason` in the inferred branch's `required` list, so
    constrained decoding cannot produce the unjustified shape at all.

    `segment_ids` is still accepted and still unused. Closing `source_refs` over
    a chunk's IDs would make the schema grow with the evidence, which is the
    shape the provider has already rejected twice, so citation membership stays
    a post-call check in `app.flow.service`. Keeping the parameter means a
    future provider-safe narrowing has one place to live.
    """
    _ = segment_ids
    return DeclaredTranscriptEvidenceBatch
