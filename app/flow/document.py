"""Two-pass reconstruction for a *document*, and nothing else.

A recorded walkthrough and a written document are reconstructed from different
evidence, and this module exists so the second can be fixed without touching
the first. Everything here is selected only when a project's segments carry no
recorded browser observation - see `FlowReconstructionService._reconstructs_a_document`
- and nothing here is imported by the capture path.

**The failure this answers.** A 32-segment PDF was reconstructed in one call
against the whole `Flow` contract. The model returned three screens with no
elements and no actions, plus three navigation edges naming three `action_id`s
it had never declared; `Flow._check_references` refused the dangling
references and the run ended as HTTP 502. The one PDF project that had
previously *succeeded* produced the same skeleton - seven screens, no elements,
no actions - and validated only because that answer happened to null every
`action_id`. Both defects are addressed here:

* **dangling references** cannot be expressed. Navigation is asked for in a
  second call against `build_scoped_navigation_model`, which pins `action_id`
  to the actions the first call actually declared, per from-screen. A real
  reference survives; an invented one is not a value the schema admits. The
  shortcut of nulling every `action_id` is deliberately not taken: it would
  discard a true claim whenever the model gets it right.
* **skeletons** are refused. `DocumentFlowDraft` requires the draft to declare
  at least one element and at least one action somewhere, and the request asks
  for them per screen. The floor is deliberately a whole-draft one rather than
  a per-screen one: a document may legitimately mention a screen in passing
  without describing a control on it, and demanding an element there would be
  asking the model to invent one. What is refused is the answer that describes
  an application as a set of named screens and nothing else.

**What is not done here.** No observation metadata is fabricated: a document's
segments are never pushed through `ObservedScreen`, `screen_requirements` or
any other reader built for a capture, because a document records no controls
and inventing a recorded one would be the same lie in the other direction.
Screens with nothing on them are *reported* (`thin_screens`) rather than
filled in.

Pure: no database, no provider, no network. The service supplies the prompt
context and makes the calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import Field, model_validator

from app.core.errors import AppError
from app.flow.prompt import (
    FlowPrompt,
    FlowPromptContext,
    build_flow_prompt,
    order_segments,
)
from app.flow.references import (
    SourcedAction,
    SourcedElement,
    SourcedRule,
    SourcedScreen,
)
from app.flow.staged import FlowDraft
from app.schemas.common import ContractModel, Identifier, NonEmptyStr
from app.schemas.flow import Screen
from app.schemas.source import SourceSegment

__all__ = [
    "DOCUMENT_STAGE1_PROMPT_VERSION",
    "MINIMUM_ACTIONS",
    "MINIMUM_ELEMENTS",
    "DeclaredScreen",
    "DocumentBatch",
    "DocumentBatchDraft",
    "DocumentFlowDraft",
    "SegmentQuote",
    "build_document_screens_prompt",
    "build_document_screens_repair_prompt",
    "merge_document_drafts",
    "plan_document_batches",
    "thin_screens",
    "without_quotes",
]

#: Versioned on its own, because this prompt is the document path's and shares
#: no text with the capture stages. Bumped when the task wording below changes.
#: 1 - first version: screens with their elements, actions and rules, no
#:     navigation, with the per-screen demand the single-pass prose prompt did
#:     not make.
#: 2 - adds the optional `supporting_quotes`, so a precise span can be derived
#:     from a verified quotation. Bumping this is what stops a checkpoint
#:     written under version 1 from being reused as though it had been asked
#:     for quotations.
#: 3 - states the element and action floors as two separate requirements. A real
#:     31-segment run returned 3 screens with elements and no actions, which the
#:     contract refuses; version 2's wording ("no screen has any element or any
#:     action is not an answer") was literally satisfiable by elements alone, so
#:     the prompt understated the rule it was going to be judged by. Bumped
#:     rather than edited in place because a checkpoint written under version 2
#:     answers a different question, and reuse must not cross that line - the
#:     one completed document checkpoint in this deployment (CampusOne batch 0)
#:     therefore becomes non-reusable, which is the correct outcome.
#: 4 - `DeclaredScreen`: `elements` and `actions` became *required* in the schema
#:     sent to the provider. The prose did not change, but the question did -
#:     the required array is part of the request, and v3's was
#:     `['screen_id', 'name']`, which is why two consecutive answers omitted
#:     both keys entirely. Bumped because a *batched* checkpoint written under
#:     v3 could legitimately hold screens with neither (the one-of-each floor
#:     applies to the merged document, not to a single batch), and reusing one
#:     under this contract would reintroduce the shape it now forbids.
#: **v5 — `source_refs` required on every claim the gate blocks on.** The same
#: mechanism one layer deeper, and the eighth occurrence of it here. A
#: 119-segment CivicDesk UAT specification returned 18 claims with 17 sets of
#: references and one element — `screens[1].elements[1]` — with none; the
#: bounded repair was spent naming that exact path and returned an element with
#: no references again. `SourceRefs` carries `default_factory=list`, so
#: `source_refs` was in no `required` array anywhere in the request: the decoder
#: was never obliged to cite evidence for any claim, and prose cannot override
#: that. `app.flow.references` closes it; see that module for the full account.
#:
#: Bumped because the request changed even though the prose did not, and because
#: a batched v4 checkpoint can legitimately hold a claim with no `source_refs` —
#: exactly the shape this contract now forbids — so reusing one under v5 would
#: reintroduce the defect through the resume path.
DOCUMENT_STAGE1_PROMPT_VERSION = 5

#: The floor a document draft has to clear. Whole-draft rather than per-screen,
#: for the reason in the module docstring: a per-screen floor would be a
#: standing invitation to invent a control for a screen the document only
#: mentions. One of each is what separates "a reconstruction" from "a list of
#: screen names", which is the defect this exists to catch.
MINIMUM_ELEMENTS = 1
MINIMUM_ACTIONS = 1


class SegmentQuote(ContractModel):
    """One exact quotation the model offers for one segment.

    **A sibling of the screens rather than a field on each citation, and that is
    forced by the model tree.** The document stage answers the shared
    `FlowDraft` contract, whose `Screen` -> `Element` -> `SourceRef` nesting the
    *capture* path's stage 1 also answers. Making `supporting_quote` visible on
    `SourceRef` would therefore add a field to the protected capture prompt,
    which this workstream must not do, and building a parallel
    `DocumentScreen`/`DocumentElement` tree to carry it would be the
    document-only span format it must not introduce either.

    So the quotations arrive alongside the draft, keyed by segment, and the
    server localises them through exactly the same
    `app.evidence.spans.locate_quotation` the transcript path uses and applies
    them with the same `apply_segment_spans`. One span mechanism, one
    verification rule, two ways of asking.
    """

    segment_id: Identifier = Field(
        description="A segment id from the catalogue above, copied verbatim."
    )
    quote: NonEmptyStr = Field(
        description=(
            "The exact words from THAT segment that support what you declared "
            "about it, copied character for character. Checked on the server: a "
            "quotation that cannot be found, or that appears more than once in "
            "its segment, is discarded."
        )
    )


class DeclaredScreen(SourcedScreen):
    """A screen as the *provider* must return it: both arrays always present.

    **Now also: with evidence on every claim.** The base is
    `app.flow.references.SourcedScreen`, which re-declares `source_refs`
    with no default and `min_length=1` on the screen and on every element,
    validation, action and rule it contains. That is the eighth occurrence of
    the mechanism described below, one level deeper than the sixth: this class
    already forced the two *arrays* to be present, and the items inside them
    were still free to carry no references. A CivicDesk reconstruction proved
    it — 17 of 18 claims cited evidence and the eighteenth did not, twice.

    The two obligations are independent and both are kept: `elements` and
    `actions` must be present (below), and anything in them must be sourced
    (`SourcedScreen`).

    **The sixth occurrence of one mechanism, and the reason this class exists.**
    A field declared with a default never enters a JSON Schema's `required`
    array, so a schema-constrained decoder is free to omit it - and Gemini does.
    `app.testgen.schemas` records the five earlier instances; this is the same
    defect in the document path's screen contract.

    The evidence is a captured run. A 31-segment specification that states "sign
    in, view a minimal dashboard, submit a leave request", "A 'Sign out' action
    returns to S-01", "Selecting 'Cancel' returns to S-02 without submitting"
    and "Select 'Apply for Leave'" came back twice - the first attempt and its
    repair - with **no `actions` key on any screen at all**. Not an empty array:
    the key was absent. The model plainly understood the journey, because it
    emitted `sign-in-button`, `apply-for-leave-action`, `sign-out-action`,
    `submit-button` and `cancel-button` as *elements*. It simply had no
    structural obligation to produce an `actions` array, and `Screen.required`
    was `['screen_id', 'name']`.

    Neither response was truncated (`stop_reason: STOP`, 3,371 and 5,390 output
    tokens of a 16,000 ceiling), and the repair prompt said in words to ADD the
    missing actions. Prose cannot win against a decoder that has been told the
    field is optional, which is why this is a schema fix and not a prompt one.

    **What it does and does not demand.** Re-declaring the two fields with no
    default puts them in `required`, which survives
    `app.llm.gemini.gemini_response_schema` - unlike `minItems`, which that
    converter strips. So the decoder must emit both keys; it may still emit `[]`
    for a screen the document only mentions in passing, and nothing here invents
    an action. The one-element-and-one-action floor on `DocumentFlowDraft` is
    unchanged and is still what refuses a draft that describes nothing.

    **Generation only.** `Screen` itself is deliberately untouched: a stored flow
    may legitimately hold a screen with neither, and requiring them on the
    persisted contract would make historical artifacts unreadable. This subclass
    is used for the shape asked *of the provider*, exactly as
    `GeneratedTestSuite` is on the test-generation side.
    """

    # The item types come from `SourcedScreen`, so each entry owes evidence;
    # the field re-declaration here is what keeps the two *keys* required.
    elements: list[SourcedElement] = Field(  # type: ignore[assignment]
        description=(
            "Every control the document names on this screen - a field, a "
            "button, a link, a table, a heading it treats as content - each "
            "citing the segment that names it. Return [] only when the document "
            "names none on this screen; never invent one to fill it."
        ),
    )
    actions: list[SourcedAction] = Field(  # type: ignore[assignment]
        description=(
            "Every step the document says a user performs on this screen - "
            "signing in, moving to another screen, submitting, cancelling, "
            "signing out - each citing the segment that states it. A control a "
            "user operates belongs here as well as in `elements`: the button is "
            "an element, pressing it is an action. Return [] only when the "
            "document states no step on this screen; never invent one."
        ),
    )


class DocumentBatchDraft(FlowDraft):
    """One batch's answer: a draft that may offer quotations, with no floor.

    The floor - at least one element and one action somewhere - belongs to the
    *whole* document, not to a window of it, and
    `FlowReconstructionService._document_screens_batched` says why: a batch may
    legitimately cover a page of preamble. So the quotation field lives here,
    where every document call can use it, and the floor lives one level up.
    """

    #: Overridden solely to swap in `DeclaredScreen`, so the schema sent to the
    #: provider marks `elements` and `actions` required. Everything else about
    #: the field - the minimum of one screen, the validation, the downstream
    #: handling - is `FlowDraft`'s and is unchanged; `without_quotes` re-validates
    #: through `FlowDraft` and the permissive `Screen` on the way to the
    #: artifact, so a screen that returns `[]` is still accepted there.
    screens: list[DeclaredScreen] = Field(min_length=1)

    #: Flow-level rules owe evidence too — `walk_claims` yields them with
    #: `requires_refs` at its default, and the CivicDesk fix would have a hole
    #: in it if a rule hoisted above the screens could still cite nothing.
    #: Overridden only to swap the item type; the default stays, because a batch
    #: covering a page of preamble may legitimately declare no flow-level rule.
    rules: list[SourcedRule] = Field(  # type: ignore[assignment]
        default_factory=list, description="Rules spanning the whole flow."
    )

    supporting_quotes: list[SegmentQuote] = Field(
        default_factory=list,
        description=(
            "OPTIONAL. Exact quotations backing what you declared, one per "
            "segment you want to pinpoint. Omit entirely when no short passage "
            "carries the claim; never paraphrase or invent one to fill it."
        ),
    )


class DocumentFlowDraft(DocumentBatchDraft):
    """A `FlowDraft` that must describe an application, not just name screens.

    Identical to `FlowDraft` in every field - this is the same contract the
    capture path's stage 1 answers - and different only in refusing the one
    answer that is schema-valid and useless: screens with no elements and no
    actions anywhere.

    The refusal is a *repairable output failure*, so the bounded repair loop
    may re-ask with the reason, and at a repair budget of zero it fails loudly
    with a diagnostic rather than persisting an empty flow.

    A plain class rather than something built per run: unlike the capture
    path, whose per-screen bounds come from what a recording observed, this
    floor is the same for every document. The bound is enforced here on the
    way back rather than in the schema sent to the provider, because array
    lengths are stripped from the request (`app.llm.gemini`).
    """

    @model_validator(mode="after")
    def _check_document_substance(self) -> DocumentFlowDraft:
        elements = sum(len(screen.elements) for screen in self.screens)
        actions = sum(len(screen.actions) for screen in self.screens)
        problems: list[str] = []
        if elements < MINIMUM_ELEMENTS:
            problems.append(
                f"the draft declares {elements} element(s) across {len(self.screens)} "
                "screen(s); a document that describes an application describes "
                "something on at least one of its screens. Declare the controls the "
                "source names, each citing the segment that names it"
            )
        if actions < MINIMUM_ACTIONS:
            problems.append(
                f"the draft declares {actions} action(s) across {len(self.screens)} "
                "screen(s); a document that describes a user journey describes at "
                "least one thing a user does. Declare the steps the source states, "
                "each citing the segment that states it"
            )
        if problems:
            raise ValueError("; ".join(problems))
        return self


#: Appended to the shared prompt's TASK for the document path. It asks for the
#: thing the single-pass prose prompt left implicit - the controls and the
#: steps - and says plainly that naming screens is not a reconstruction.
_DOCUMENT_TASK = (
    "Reconstruct the screens this document describes, with their elements, "
    "actions and business rules. Do not produce navigation — that is the next "
    "step.\n\n"
    "For each screen, declare:\n"
    "  - every control the document names on it (a field, a button, a link, a "
    "table, a heading the document treats as content), as an element citing "
    "the segment that names it;\n"
    "  - every step the document says a user performs there, as an action "
    "citing the segment that states it;\n"
    "  - every rule the document states about it.\n\n"
    "A screen the document only mentions in passing may legitimately have no "
    "elements and no actions — do not invent one to fill it.\n\n"
    "TWO REQUIREMENTS, BOTH CHECKED SEPARATELY, AND A DRAFT THAT MISSES EITHER "
    "IS REJECTED:\n"
    "  1. at least one ELEMENT somewhere in the draft;\n"
    "  2. at least one ACTION somewhere in the draft.\n\n"
    "Declaring controls and no actions does not satisfy the second: a document "
    "that describes a user journey — signing in, moving from one screen to "
    "another, submitting something, cancelling something, signing out — "
    "describes things a user *does*, and each of those is an action on the "
    "screen where it happens. List them. If the document states a step, it "
    "belongs in `actions` on that screen, citing the segment that states it; "
    "naming the screens and their fields alone describes the document as a list "
    "of names and will be rejected.\n\n"
    "Everything you declare must cite a segment from the catalogue above; "
    "nothing the document does not state belongs in the result.\n\n"
    "You may also return `supporting_quotes`: for any segment you want to "
    "pinpoint, the exact words in it that back what you declared, copied "
    "character for character. It is optional and it is checked \u2014 a quotation "
    "that cannot be found in that segment, or that appears in it more than "
    "once, is discarded and the citation stands unchanged. Copy verbatim, keep "
    "it to the clause that carries the claim, quote only from the segment you "
    "name, and leave it out rather than paraphrasing."
)


def build_document_screens_prompt(
    context: FlowPromptContext,
    segments: Sequence[SourceSegment],
    *,
    max_segments: int | None = None,
) -> FlowPrompt:
    """Pass 1: the screens a document describes, with what is on them.

    Built on `build_flow_prompt` - the same catalogue, the same traceability
    rules, the same budgeting and the same hard cap - with only the TASK
    replaced. The capture stages compose the shared prompt the same way and are
    untouched by this: each supplies its own task text and its own system
    prompt, and none of them reads this one.
    """
    base = (
        build_flow_prompt(context, segments)
        if max_segments is None
        else build_flow_prompt(context, segments, max_segments=max_segments)
    )
    catalogue, _ = base.user.split("\n\nTASK\n\n")
    return FlowPrompt(
        system=base.system,
        user=f"{catalogue}\n\nTASK\n\n{_DOCUMENT_TASK}",
        prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
        segment_count=base.segment_count,
        segment_ids=base.segment_ids,
    )


def build_document_screens_repair_prompt(
    prompt: FlowPrompt,
    *,
    problems: Sequence[str],
    previous_json: str | None = None,
) -> FlowPrompt:
    """Re-ask pass 1, naming what the last answer was missing.

    Delegates to the shared repair builder so the repair contract is the one
    every other stage uses; only the instruction is the document path's.
    """
    from app.flow.prompt import _repair_prompt

    return _repair_prompt(
        prompt,
        problems=problems,
        previous_json=previous_json,
        artifact_label="screens",
        instruction=(
            "Return the corrected screens as the same structured output. Keep "
            "what was already right and fix every problem listed above — a "
            "problem above is something MISSING, so correcting it means ADDING "
            "what the document names, not renaming what is there. Each problem "
            "names the exact path it is about; answer that path.\n\n"
            "A problem saying an item carries no `source_refs` means that item "
            "must cite at least one segment ID from the SOURCE SEGMENTS "
            "catalogue above that actually states it. If no segment states it, "
            "REMOVE the item instead — an item the document does not support "
            "must not be kept by attaching a reference that does not support "
            "it, and must never cite a segment chosen by position or because it "
            "was nearby.\n\n"
            "Cite only segment IDs from the SOURCE SEGMENTS catalogue above, "
            "copied verbatim, and never invent a control the document does not "
            "mention. Do not produce navigation — that is the next step. Return "
            "only the structured output, with no commentary."
        ),
    )


def without_quotes(draft: DocumentBatchDraft) -> dict[str, Any]:
    """`draft` as a plain `FlowDraft` payload, with the quotations removed.

    The quotations are an *input* to span derivation, not part of the artifact:
    they are model-generated text, and the canonical segment text is already the
    source of truth. Stripping them here is what lets the draft be re-validated
    through the base contract, which is where `FlowDraft` would otherwise refuse
    a field it does not declare.
    """
    payload = draft.model_dump(mode="json")
    payload.pop("supporting_quotes", None)
    return payload


def thin_screens(screens: Sequence[Screen]) -> tuple[str, ...]:
    """Screens that ended up with neither an element nor an action.

    Reported, never filled in. A document may mention a screen without
    describing anything on it, and that is a fact about the document worth
    surfacing - the alternative, inventing a control so the screen looks
    complete, is the failure this whole module is built to avoid.
    """
    return tuple(
        screen.screen_id for screen in screens if not screen.elements and not screen.actions
    )


# --- Bounded batching for a long document -------------------------------------
#
# Pass 1 above asks one call for the screens of a whole document. That is the
# right shape for the 32-segment PDF this module was written for, and the wrong
# one for a 300-segment specification: `build_flow_prompt` admits a catalogue up
# to `flow_max_segments`, so a document just under the cap produced a single
# call carrying several hundred segments — the same unbounded request that
# `app.flow.batching` exists to stop on the capture path.
#
# **The unit is a window of consecutive segments, not a screen.** This is the
# one structural difference from `app.flow.batching`, and it is forced by the
# evidence rather than chosen: a capture records which screen each observation
# belongs to, so a batch there is a whole number of observed screens. A document
# records no such thing — which screen a paragraph describes is the *answer*
# pass 1 produces, not an input to planning. So the only ordering a document
# offers is its own, and the unit is a span of it.
#
# **A window therefore cannot be screen-aligned, so merging is part of the
# design.** Two windows of one document may each describe the same screen, and
# `_reconcile_drafts` on the capture path is explicit that it concatenates
# because "a screen belongs to exactly one batch" — true there, false here.
# `merge_document_drafts` is the document path's answer: screens of the same id
# are one screen, and their elements, actions, rules and citations are unioned.
#
# **The cap is not raised.** A document above `flow_max_segments` keeps the
# refusal it has always had, for the budget reason the transcript path states in
# `FlowReconstructionService._generate_transcript_flow`: dividing an oversized
# input into calls makes it *possible* to process, not safe to, because the call
# count grows with the segment count. What batching changes is the size of each
# call below the cap, which is a different question.


@dataclass(frozen=True)
class DocumentBatch:
    """One pass-1 call: a window of consecutive segments, plus leading context.

    Primary ownership and what the call reads are deliberately two different
    fields, for the reason `app.flow.transcript.TranscriptChunk` keeps them
    apart:

    * `own_segment_ids` is what this batch is *responsible for*. Every accepted
      segment is owned by exactly one batch, so a coverage count over these is a
      partition — nothing is missed and nothing is counted twice.
    * `segment_ids` is what the call is *sent*, which is the owned segments plus
      a few trailing segments of the previous batch as context. A requirement
      stated across a paragraph boundary would otherwise be invisible to both
      calls.

    Conflating the two is what would make coverage accounting wrong, which is
    why the overlap is never silently folded into ownership.
    """

    index: int
    own_segment_ids: tuple[str, ...]
    segment_ids: tuple[str, ...]
    segments: tuple[SourceSegment, ...]
    #: True when this batch is a single segment that exceeds `max_chars` on its
    #: own. It cannot be made smaller, so it is sent alone and the caller is
    #: told by this flag rather than by a silent truncation.
    oversized: bool = False

    @property
    def own_count(self) -> int:
        return len(self.own_segment_ids)

    @property
    def context_segment_ids(self) -> tuple[str, ...]:
        """The leading context: sent, but owned by an earlier batch."""
        own = frozenset(self.own_segment_ids)
        return tuple(key for key in self.segment_ids if key not in own)


def plan_document_batches(
    segments: Sequence[SourceSegment],
    *,
    max_segments: int,
    max_chars: int,
    overlap: int = 0,
) -> list[DocumentBatch]:
    """Divide a document into bounded pass-1 units.

    Deterministic and total. Segments are put in catalogue order by the same
    `order_segments` the prompt layer uses, every segment is owned by exactly
    one batch, ownership is contiguous and gap-free, and each batch's sent size
    respects both bounds — except a single segment that exceeds `max_chars` by
    itself, which is sent alone and marked `oversized` because the alternative
    is dropping it.

    Raises `ValueError` on a non-sensible bound, which is a caller bug rather
    than a property of any document, and `AppError` on a document this cannot
    describe: no segments at all, or two segments sharing an id.
    """
    if max_segments < 1:
        raise ValueError(f"max_segments must be >= 1, got {max_segments}")
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")

    if not segments:
        raise AppError(
            "no source segments to plan document batches from",
            details={"stage": "document_batching"},
        )

    ordered = order_segments(segments)
    seen: set[str] = set()
    repeated_ids: set[str] = set()
    for segment in ordered:
        if segment.segment_id in seen:
            repeated_ids.add(segment.segment_id)
        seen.add(segment.segment_id)
    repeated = sorted(repeated_ids)
    if repeated:
        # A malformed collection rather than a large one. Refused before any
        # call, because ownership cannot be a partition if an id appears twice
        # and every coverage guarantee downstream rests on that.
        raise AppError(
            "duplicate source segment ids cannot be divided into batches",
            details={
                "stage": "document_batching",
                "duplicate_count": len(repeated),
                "duplicate_sample": repeated[:20],
            },
        )

    # Context can never crowd out the owned segment that makes progress: a batch
    # always owns at least one segment, so an overlap at or above the bound is
    # clamped rather than deadlocking the plan.
    effective_overlap = min(overlap, max_segments - 1)

    batches: list[DocumentBatch] = []
    position = 0
    while position < len(ordered):
        context = (
            list(batches[-1].segments[-effective_overlap:]) if batches and effective_overlap else []
        )
        # Only genuinely preceding segments are context, and only ones this
        # batch does not own.
        context_chars = sum(len(segment.text) for segment in context)

        own: list[SourceSegment] = []
        own_chars = 0
        while position < len(ordered):
            candidate = ordered[position]
            length = len(candidate.text)
            if own and (
                len(context) + len(own) + 1 > max_segments
                or context_chars + own_chars + length > max_chars
            ):
                break
            own.append(candidate)
            own_chars += length
            position += 1
            if len(context) + len(own) >= max_segments:
                break

        oversized = len(own) == 1 and own_chars > max_chars
        if oversized:
            # One segment larger than a whole batch's character bound. It gets
            # the call to itself, with no context, so the bound is breached by
            # exactly the thing that cannot be made to fit and by nothing else.
            context = []

        sent = (*context, *own)
        batches.append(
            DocumentBatch(
                index=len(batches),
                own_segment_ids=tuple(segment.segment_id for segment in own),
                segment_ids=tuple(segment.segment_id for segment in sent),
                segments=tuple(sent),
                oversized=oversized,
            )
        )
    return batches


def _dedup(models: Sequence[Any]) -> list[Any]:
    """First-seen order, duplicates by whole value removed.

    Keyed on the serialised model rather than on an id, because what makes two
    citations the same citation is every field of them: a segment cited twice at
    different confidences is two different claims about that segment.
    """
    seen: set[str] = set()
    kept: list[Any] = []
    for model in models:
        key = model.model_dump_json()
        if key not in seen:
            seen.add(key)
            kept.append(model)
    return kept


def merge_document_drafts(
    drafts: Sequence[FlowDraft],
) -> tuple[FlowDraft, tuple[dict[str, Any], ...]]:
    """Combine per-batch drafts into one, merging entities of the same identity.

    The document path's counterpart to `_reconcile_drafts`, and deliberately not
    the same function. That one concatenates screens and says why it may: on the
    capture path "a screen belongs to exactly one batch", because batches there
    are cut along screen boundaries. A document's batches are windows of text,
    so the same screen can be described in two of them, and concatenating would
    produce two screens with one `screen_id` - which `Flow._check_references`
    rejects as a duplicate identifier. Merging is therefore not an optimisation
    here; it is what makes a batched document reconstruction expressible at all.

    **Identity is the declared id, and nothing else.** Two screens are the same
    screen when they carry the same `screen_id`, and never because their names
    look similar: a document may well describe two distinct screens in similar
    words, and guessing from a name is exactly the unsupported merge the engine
    must not make.

    **Evidence is unioned, never replaced.** When two batches describe one
    screen, the merged screen carries the elements, actions, rules and citations
    of both, with duplicates collapsed by whole value. A later batch's citation
    is never dropped in favour of an earlier one, because both are true: the
    document really did describe that control in two places.

    **Scalar disagreements are surfaced, not resolved by convenience.** Where
    two batches give one entity a different name, label, outcome or rule text,
    the first batch's value stands - it is the one that saw the earlier part of
    the document - and the disagreement is returned as a conflict so that it
    reaches the run summary and, through it, human review. Nothing silently
    picks the more convenient value, and nothing invents a third.

    Returns the merged draft and the conflicts found, as JSON-safe records fit
    for `processing_runs.input_summary`.
    """
    if not drafts:
        raise AppError(
            "no document drafts to merge",
            details={"stage": "document_batching"},
        )

    conflicts: list[dict[str, Any]] = []

    def note(kind: str, **fields: Any) -> None:
        conflicts.append({"kind": kind, **fields})

    # Rule ids are unique across the *whole* flow - `Flow._check_references`
    # pools screen-scoped and flow-scoped rules - so one registry governs both,
    # and a rule that turns up in two scopes is settled here rather than failing
    # validation later.
    rule_owner: dict[str, str] = {}
    rule_by_id: dict[str, Any] = {}
    rule_order: dict[str, list[str]] = {}

    def add_rule(rule: Any, *, scope: str) -> None:
        """Place one rule in its scope, or merge it into where it already lives."""
        existing = rule_by_id.get(rule.rule_id)
        if existing is None:
            rule_owner[rule.rule_id] = scope
            rule_by_id[rule.rule_id] = rule
            rule_order.setdefault(scope, []).append(rule.rule_id)
            return
        owner = rule_owner[rule.rule_id]
        if owner != scope:
            note(
                "rule_scope",
                rule_id=rule.rule_id,
                kept_scope=owner or "flow",
                discarded_scope=scope or "flow",
            )
        elif existing.description != rule.description:
            note(
                "rule_description",
                rule_id=rule.rule_id,
                kept=existing.description,
                discarded=rule.description,
            )
        # Either way the citations of both are kept: the rule is the same claim
        # under the same id, and a batch's evidence for it is not forfeit
        # because another batch stated it first or placed it elsewhere.
        rule_by_id[rule.rule_id] = existing.model_copy(
            update={"source_refs": _dedup([*existing.source_refs, *rule.source_refs])}
        )

    screen_order: list[str] = []
    screens: dict[str, Any] = {}
    elements: dict[str, dict[str, Any]] = {}
    element_order: dict[str, list[str]] = {}
    actions: dict[str, dict[str, Any]] = {}
    action_order: dict[str, list[str]] = {}
    screen_rules: dict[str, list[str]] = {}

    for draft in drafts:
        for screen in draft.screens:
            key = screen.screen_id
            if key not in screens:
                screen_order.append(key)
                screens[key] = screen
                elements[key] = {}
                element_order[key] = []
                actions[key] = {}
                action_order[key] = []
                screen_rules[key] = []
            else:
                first = screens[key]
                if screen.name != first.name:
                    note(
                        "screen_name",
                        screen_id=key,
                        kept=first.name,
                        discarded=screen.name,
                    )
                screens[key] = first.model_copy(
                    update={
                        "description": first.description or screen.description,
                        "source_refs": _dedup([*first.source_refs, *screen.source_refs]),
                    }
                )

            for element in screen.elements:
                known = elements[key].get(element.element_id)
                if known is None:
                    elements[key][element.element_id] = element
                    element_order[key].append(element.element_id)
                    continue
                if (known.label, known.element_type) != (
                    element.label,
                    element.element_type,
                ):
                    note(
                        "element",
                        screen_id=key,
                        element_id=element.element_id,
                        kept={"label": known.label, "element_type": known.element_type},
                        discarded={
                            "label": element.label,
                            "element_type": element.element_type,
                        },
                    )
                if (
                    known.required is not None
                    and element.required is not None
                    and known.required != element.required
                ):
                    note(
                        "element_required",
                        screen_id=key,
                        element_id=element.element_id,
                        kept=known.required,
                        discarded=element.required,
                    )
                elements[key][element.element_id] = known.model_copy(
                    update={
                        "required": known.required
                        if known.required is not None
                        else element.required,
                        "validations": _dedup([*known.validations, *element.validations]),
                        "source_refs": _dedup([*known.source_refs, *element.source_refs]),
                    }
                )

            for action in screen.actions:
                known = actions[key].get(action.action_id)
                if known is None:
                    actions[key][action.action_id] = action
                    action_order[key].append(action.action_id)
                    continue
                if known.description != action.description:
                    note(
                        "action",
                        screen_id=key,
                        action_id=action.action_id,
                        kept=known.description,
                        discarded=action.description,
                    )
                actions[key][action.action_id] = known.model_copy(
                    update={
                        "element_id": known.element_id
                        if known.element_id is not None
                        else action.element_id,
                        "outcome": known.outcome or action.outcome,
                        "source_refs": _dedup([*known.source_refs, *action.source_refs]),
                    }
                )

            for rule in screen.rules:
                before = set(rule_by_id)
                add_rule(rule, scope=key)
                if rule.rule_id not in before:
                    screen_rules[key].append(rule.rule_id)

        for rule in draft.rules:
            add_rule(rule, scope="")

    merged_screens: list[Screen] = []
    for key in screen_order:
        base = screens[key]
        merged_screens.append(
            base.model_copy(
                update={
                    "elements": [elements[key][eid] for eid in element_order[key]],
                    "actions": [actions[key][aid] for aid in action_order[key]],
                    "rules": [rule_by_id[rid] for rid in screen_rules[key]],
                }
            )
        )

    name = next((draft.name for draft in drafts if draft.name), "Reconstructed flow")
    description = next((draft.description for draft in drafts if draft.description), None)
    entry = next((draft.entry_screen_id for draft in drafts if draft.entry_screen_id), None)
    declared = {screen.screen_id for screen in merged_screens}

    merged = FlowDraft(
        name=name,
        description=description,
        # Dropped rather than carried into a dangling reference, exactly as
        # `_reconcile_drafts` does it: a batch-local entry screen that no
        # surviving screen declares is not an entry screen.
        entry_screen_id=entry if entry in declared else None,
        screens=merged_screens,
        rules=[rule_by_id[rid] for rid in rule_order.get("", [])],
        source_refs=_dedup([ref for draft in drafts for ref in draft.source_refs]),
    )
    # **Round-tripped so the schema actually re-runs on the merged result.**
    # The screens above are built with `model_copy` and handed over as model
    # instances, and `ContractModel` does not set `revalidate_instances` — so
    # pydantic's default of "never" applies and `Screen._check_internal_references`
    # would not run on anything assembled here. A merge defect could therefore
    # have reached the artifact as a screen the schema would have refused if it
    # had been parsed. Serialising and re-parsing costs one pass and makes every
    # screen-level and draft-level validator a gate on the merge, not just on
    # what the provider sent.
    return FlowDraft.model_validate(merged.model_dump()), tuple(conflicts)
