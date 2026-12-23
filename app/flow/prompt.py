"""Flow reconstruction prompt construction (M3).

Pure text assembly. This module turns a project's `SourceSegment`s into the
system and user prompts handed to `app.llm.LLMProvider.generate_structured`.
It imports no database, no SQLAlchemy, no FastAPI and no vendor SDK, makes no
network call and persists nothing — every function here is a deterministic
function of its arguments, so the same segments always produce byte-identical
prompts.

The *output* contract is `app.schemas.Flow`, and the provider constrains
generation to that JSON schema. The prompt therefore states only what the
schema cannot express: the traceability rules from `docs/ARCHITECTURE.md` ->
Traceability contract, and the cross-reference rules the schema validates
after the fact.

Budgeting is deliberately a hard limit: over the cap this module raises rather
than dropping segments, because silently truncating the evidence would produce
a flow whose `source_refs` no longer describe the whole input.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.core.errors import AppError
from app.core.ids import parse_segment_id
from app.evidence.modality import segment_metadata

# One projection of the evidence, imported rather than restated: the checklist
# and the guard that scores it must name the same controls and the same
# segments. `completeness` imports no database and no SDK, so the purity this
# module is pinned on is unaffected.
from app.flow.completeness import InteractionGroup, MovementRequirement, ObservedControl
from app.schemas.source import SourceSegment

#: Bumped whenever `SYSTEM_PROMPT` or the rendering format changes, so a stored
#: flow can be traced to the prompt that produced it (via
#: `llm_calls.request_metadata`).
#:
#: 2 — added the CONSTRUCTION ORDER section (rules 10-14), which fixes the
#: order the flow is built in and makes a dangling navigation `action_id` an
#: explicit pre-return check. Rules 1-9 are unchanged from version 1.
#: 3 — added the shared LANGUAGE section, so segments in other languages and
#: code-switched speech are reasoned over without being translated. The
#: traceability and structural rules are unchanged.
#: 4 — added the shared OBSERVED SOURCE MATERIAL section, which tells the
#: model that a recorded walkthrough segment is evidence rather than prose,
#: after a real run read nine recorded interactions and declared no actions.
#: 5 — scoped `confidence` in that section, after a real run marked one
#: recorded interaction "inferred" to explain a screen-name normalisation.
#: 6 — said in that section that every recorded interaction is owed a
#: citation and that merging is the way to afford it, after a 219-segment run
#: represented 6 of 6 controls and 0 of 140 interactions.
PROMPT_VERSION = 6

#: Kept as a name so the f-string renderers below stay readable.
NEWLINE = chr(10)

#: Largest number of segments allowed in one reconstruction. The caller may
#: override it; the service wires this to `Settings.flow_max_segments`.
DEFAULT_MAX_SEGMENTS = 400

#: Rules 1-5, shared verbatim by the single-pass prompt and both staged
#: prompts, so the traceability contract cannot drift between them. Extracted,
#: not rewritten: a test asserts `SYSTEM_PROMPT` is unchanged by the
#: extraction, and another asserts every prompt carries this block.
TRACEABILITY_RULES = """\
TRACEABILITY RULES (mandatory)

1. Cite only segment IDs that appear in the SOURCE SEGMENTS catalogue below, \
copied verbatim. Never invent, abbreviate, reformat or guess an ID, and never \
cite an ID that is not in the catalogue.
2. Every meaningful claim you produce — every screen, element, action, rule, \
navigation edge and validation — must carry at least one entry in its \
`source_refs`. An item with an empty `source_refs` list will be rejected.
3. Use confidence "explicit" when the cited segment states the claim directly, \
in its own words.
4. Use confidence "inferred" when you derived the claim from the segment rather \
than reading it there. Every inferred reference MUST also carry an \
`inference_reason` explaining, in one sentence, why the claim follows from that \
segment. An inferred reference without a reason will be rejected.
5. Do not invent screens, elements, actions or rules the source does not \
support. If the source is silent on something, leave it out or leave the field \
null. Completeness is never a reason to fabricate. It is correct to return a \
small flow when the source describes a small flow.\
"""

#: Shared verbatim by the single-pass prompt and both staged prompts, for the
#: same reason `TRACEABILITY_RULES` is: the contract must not drift between
#: them. Unnumbered, because the three prompts number their own rules to
#: different totals.
#:
#: Segments can arrive in any language — audio transcription preserves what was
#: actually spoken, so a project may hold Tamil, Hindi/English code-switching
#: and English side by side. None of this relaxes traceability: a citation must
#: still name the segment that carries the claim, whatever language it is in.
LANGUAGE_RULES = """\
LANGUAGE

The SOURCE SEGMENTS may be in any language, and different segments may be in \
different languages. Some are transcribed speech, so a single segment may mix \
two languages in one sentence — Hindi and English together, for example. Read \
and reason over all of them equally.

* Never translate a segment and then treat the translation as what the segment \
says. The segment text is the evidence, exactly as written.
* `source_refs` work identically whatever the language: cite the ID of the \
segment that actually carries the claim, copied verbatim from the catalogue.
* Write `name`, `description`, `label` and `outcome` in the vocabulary of the \
segments they come from. Where a screen or control is named in the source's own \
language and script, keep that name — do not anglicise it.
* The IDs you mint (`screen_id`, `element_id`, `action_id`, `rule_id`) are the \
one exception: they must be ASCII lowercase slugs — letters, digits, hyphens \
and underscores only — even when the source is in another script. Transliterate \
or use a short descriptive English slug for the ID, and keep the original \
wording in the `name` or `description`.
* When two segments in different languages describe the same screen or action, \
treat them as the same thing and cite both.\
"""

#: Shared verbatim by the single-pass prompt and both staged prompts, like
#: `TRACEABILITY_RULES` and `LANGUAGE_RULES`.
#:
#: Some source material is not prose at all: a walkthrough capture is a
#: machine-written record of a real session, where each segment is one
#: observed fact. The distinction matters because rule 5 ("do not invent")
#: and prose caution combine badly on such material - a real run read nine
#: recorded interactions and declared no actions at all, which rule 5 appears
#: to permit. This section tells the model what that material *is*, so
#: representing it is understood as reporting rather than inventing.
#: `app.flow.completeness` enforces the same thing deterministically on the
#: way back, so the rules here are not the only line of defence.
OBSERVED_SOURCE_RULES = """\
OBSERVED SOURCE MATERIAL

Some segments are not prose. A recorded walkthrough writes one segment per \
observed fact, in three shapes you will recognise:

* a screen, which lists that screen's headings, fields, buttons and links;
* a user interaction — clicking, filling, selecting, checking, pressing or \
submitting a named control on a named screen;
* a movement from one screen to another.

Treat these as direct evidence, not as background colour. A recorded \
interaction is not a suggestion that something might happen: it is a record \
that a real user did it, so representing it is reporting what the source \
says, never inventing. Declaring nothing for a screen whose interactions \
were recorded loses the very evidence the source exists to provide.

* A recorded interaction must appear as an action on the screen it happened \
on, citing the segment that records it. Every recorded interaction, not a \
representative one: a screen listed with thirty-six of them owes all \
thirty-six a citation.
* You may merge. Several interactions that form one step — filling a field, \
then another, then pressing the button that submits them — may become a \
single action, **provided that action's `source_refs` name every segment it \
absorbed**. What is counted is the citations, never the number of actions, so \
merging costs nothing and dropping a segment costs everything. Prefer a few \
well-named actions carrying many citations over one action per click.
* A control the source names — in a screen's own list, or as the target of \
an interaction — must appear as an element on that screen, citing a segment \
that names it.
* A recorded fact is stated outright by its segment, so cite it with \
confidence "explicit". Do not downgrade a recorded fact to "inferred"; \
reserve "inferred" for a claim you derived rather than read.
* `confidence` describes one thing only: how this claim relates to this \
segment. It is not where you record anything else you had to work out. If \
you gave a screen a readable name that differs from the `screen_key` the \
source uses, that reconciliation belongs to the screen, not to the \
interactions on it — an action citing a recorded interaction stays \
"explicit" with no `inference_reason`.
* None of this licenses invention. A control or interaction no segment \
records is still not yours to add, and rules 2 and 5 apply to every item \
you declare here.\
"""

SYSTEM_PROMPT = f"""\
You reconstruct the user-facing flow of a web application from source material \
(specifications, notes, transcripts). You are given a numbered catalogue of \
SOURCE SEGMENTS. Each segment has a stable ID in square brackets.

Reconstruct, as structured output:

* screens — the distinct views a user sees
* elements — the fields, buttons, links and controls on each screen
* actions — what a user does on a screen, and what it leads to
* business rules — constraints and policies that govern the flow
* navigation edges — how a user moves from one screen to another

{TRACEABILITY_RULES}

STRUCTURAL RULES

6. An action's `element_id`, when set, must name an element declared on the \
SAME screen as that action.
7. Every navigation edge's `from_screen_id` and `to_screen_id` must name a \
screen you declared, and its `action_id`, when set, must name an action on the \
from-screen.
8. IDs you mint (`screen_id`, `element_id`, `action_id`, `rule_id`) are short \
lowercase slugs — letters, digits, hyphens and underscores. `screen_id` and \
`rule_id` are unique across the whole flow; `element_id` and `action_id` are \
unique within their screen.
9. Set `entry_screen_id` to the screen a user starts on, when the source makes \
that clear.

CONSTRUCTION ORDER

10. Build the flow one stage at a time, and do not begin a stage until the \
one before it is complete: first the screens; then the elements on each \
screen; then every action each screen's segments explicitly describe; then \
the `action_id` of each of those actions; and only then the navigation edges.
11. An action a segment states in words — clicking a button, submitting a \
form, logging out — belongs in that screen's `actions`, not only in the \
navigation edge it causes. Declaring it does not relax rules 2 and 5: it \
still needs its own `source_refs`, and a movement the source never describes \
is still not an action.
12. A navigation edge may name an `action_id` only if you have already \
declared an action with that exact `action_id` on its `from_screen_id`. When \
no such action exists, leave `action_id` null.
13. Never point an edge at an action you did not declare. If the source \
describes a movement you cannot express as a declared action, omit the edge \
rather than invent a reference to one.
14. Before returning, check every navigation edge once more and confirm its \
`action_id` is either null or the `action_id` of an action declared on its \
from-screen. Fix any that is not.

{LANGUAGE_RULES}

{OBSERVED_SOURCE_RULES}

Write descriptions in the vocabulary of the source material. Do not add \
commentary, explanations or markdown around the structured output.\
"""


@dataclass(frozen=True)
class FlowPromptContext:
    """The application and testing scope the segments belong to.

    Mirrors `websites` / `projects` without importing the ORM: the service
    fills these from the rows it already loaded.
    """

    project_name: str
    project_description: str | None = None
    website_name: str | None = None
    website_base_url: str | None = None


@dataclass(frozen=True)
class FlowPrompt:
    """A built prompt, plus what the audit log needs to reproduce it."""

    system: str
    user: str
    prompt_version: int
    segment_count: int
    #: Catalogue IDs in the order they were rendered.
    segment_ids: tuple[str, ...]


def _format_timestamp(seconds: float) -> str:
    """Seconds -> `HH:MM:SS`, truncated to whole seconds."""
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _attributes(segment: SourceSegment) -> list[str]:
    """The parenthesised attribute list for one catalogue entry.

    Source type and ordinal are always present; page, timing and speaker
    appear only when the segment carries them.
    """
    parts = [segment.source_type.value, f"ordinal {segment.ordinal}"]

    if segment.page is not None:
        parts.append(f"page {segment.page}")

    if segment.start_time is not None:
        stamp = _format_timestamp(segment.start_time)
        if segment.end_time is not None:
            stamp = f"{stamp}-{_format_timestamp(segment.end_time)}"
        parts.append(stamp)

    speaker = segment_metadata(segment).get("speaker")
    if isinstance(speaker, str) and speaker.strip():
        parts.append(f"speaker {speaker.strip()}")

    return parts


def render_segment(segment: SourceSegment) -> str:
    """One catalogue entry: `[id] (attributes) text`.

    The text is reproduced exactly as ingested — never stripped, rewrapped or
    truncated — because it is the evidence a `source_ref` points at.
    """
    return f"[{segment.segment_id}] ({', '.join(_attributes(segment))}) {segment.text}"


def _sort_key(segment: SourceSegment) -> tuple[str, int]:
    """Group by document, then by position within that document.

    Canonical IDs (`seg_<doc-short-id>_<ordinal>`) carry both parts, so they
    sort into reading order. Anything non-canonical still sorts deterministically
    on its own ID.
    """
    try:
        parsed = parse_segment_id(segment.segment_id)
    except (TypeError, ValueError):
        return (segment.segment_id, segment.ordinal)
    return (parsed.doc_short_id, parsed.ordinal)


def order_segments(segments: Iterable[SourceSegment]) -> list[SourceSegment]:
    """Deterministic catalogue order, independent of how the caller collected them."""
    return sorted(segments, key=_sort_key)


def render_segments(segments: Iterable[SourceSegment]) -> str:
    """The whole catalogue, one entry per block, in deterministic order.

    Entries are separated by a blank line so that a segment whose text spans
    several lines (a kept-whole code block, a table row) still reads as one
    entry.
    """
    return "\n\n".join(render_segment(segment) for segment in order_segments(segments))


def _render_context(context: FlowPromptContext) -> str:
    lines = []
    if context.website_name is not None:
        application = context.website_name
        if context.website_base_url is not None:
            application = f"{application} ({context.website_base_url})"
        lines.append(f"Application: {application}")
    lines.append(f"Testing scope: {context.project_name}")
    if context.project_description is not None:
        lines.append(f"Scope description: {context.project_description}")
    return "\n".join(lines)


def build_flow_prompt(
    context: FlowPromptContext,
    segments: Sequence[SourceSegment],
    *,
    max_segments: int = DEFAULT_MAX_SEGMENTS,
) -> FlowPrompt:
    """Build the flow-reconstruction prompt for `segments`.

    Raises `AppError` when there is nothing to reconstruct from, or when the
    catalogue exceeds `max_segments`. The cap is a hard failure on purpose:
    dropping segments would break the traceability contract silently.
    """
    if max_segments < 1:
        raise ValueError(f"max_segments must be >= 1, got {max_segments}")

    if not segments:
        raise AppError(
            "no source segments to reconstruct a flow from",
            details={"project_name": context.project_name},
        )

    if len(segments) > max_segments:
        raise AppError(
            "too many source segments for one flow reconstruction",
            details={
                "segment_count": len(segments),
                "max_segments": max_segments,
                "project_name": context.project_name,
            },
        )

    ordered = order_segments(segments)
    user = (
        f"APPLICATION CONTEXT\n\n{_render_context(context)}\n\n"
        f"SOURCE SEGMENTS ({len(ordered)})\n\n"
        f"{render_segments(ordered)}\n\n"
        "TASK\n\n"
        "Reconstruct the flow described by these segments, following every "
        "traceability and structural rule you were given."
    )

    return FlowPrompt(
        system=SYSTEM_PROMPT,
        user=user,
        prompt_version=PROMPT_VERSION,
        segment_count=len(ordered),
        segment_ids=tuple(segment.segment_id for segment in ordered),
    )


def build_repair_prompt(
    prompt: FlowPrompt,
    *,
    problems: Sequence[str],
    previous_json: str | None = None,
) -> FlowPrompt:
    """Re-ask for a whole flow, given what was wrong with the last one.

    The single-pass path's repair prompt. The staged path has its own
    (`build_stage1_repair_prompt`, `build_stage2_repair_prompt`), because a
    stage can only return part of a flow and must not be told otherwise; all
    three share `_repair_prompt`'s envelope and differ only in the closing
    instruction.

    Deliberately self-contained: the seam sends one prompt per call and carries
    no conversation state, so the catalogue is resent in full — the model
    cannot pick correct segment IDs without it.

    `problems` are already-formatted lines derived by the caller from the
    structured validation report, never from a raw exception string, and
    `previous_json` is the rejected artifact so the problem paths resolve
    to something the model can actually see. It is omitted when the previous
    attempt produced no usable flow at all.

    The returned prompt keeps the same system prompt, version and catalogue, so
    every rule the first attempt was given still applies.
    """
    return _repair_prompt(
        prompt,
        problems=problems,
        previous_json=previous_json,
        instruction=(
            "Return a corrected flow as the same structured output. Fix every "
            "problem listed above and change nothing else. Cite only segment IDs "
            "from the SOURCE SEGMENTS catalogue above, copied verbatim — never "
            "invent an ID, and never cite one that is not listed. Every screen, "
            "element, action, rule, navigation edge and validation still needs at "
            "least one entry in `source_refs`, and every reference with confidence "
            '"inferred" still needs an `inference_reason`. Return only the '
            "structured output, with no commentary."
        ),
    )


def _repair_prompt(
    prompt: FlowPrompt,
    *,
    problems: Sequence[str],
    previous_json: str | None,
    instruction: str,
    artifact_label: str = "flow",
) -> FlowPrompt:
    """The shared repair envelope: catalogue, rejected artifact, problems, fix.

    Only `instruction` differs between the single-pass prompt and the two
    staged ones, because only the output contract differs. Everything else —
    resending the catalogue, showing the rejected artifact so the problem paths
    resolve, keeping the same system prompt and version — is identical, and the
    seam is single-shot either way.
    """
    if not problems:
        raise ValueError("a repair prompt needs at least one problem to fix")

    sections = [prompt.user, "", "PREVIOUS ATTEMPT WAS REJECTED", ""]
    if previous_json is not None:
        sections += [
            f"This is the {artifact_label} you returned last time:",
            "",
            previous_json,
            "",
        ]
    sections += [
        "It was rejected for these reasons:",
        "",
        *(f"- {problem}" for problem in problems),
        "",
        "CORRECT IT",
        "",
        instruction,
    ]

    return FlowPrompt(
        system=prompt.system,
        user="\n".join(sections),
        prompt_version=prompt.prompt_version,
        segment_count=prompt.segment_count,
        segment_ids=prompt.segment_ids,
    )


def build_stage1_repair_prompt(
    prompt: FlowPrompt,
    *,
    problems: Sequence[str],
    previous_json: str | None = None,
) -> FlowPrompt:
    """Re-ask stage 1, describing only stage 1's output contract.

    Navigation is deliberately absent: stage 1's schema cannot carry it, so
    asking for it would be an instruction the model could not follow.
    """
    return _repair_prompt(
        prompt,
        problems=problems,
        previous_json=previous_json,
        artifact_label="screens",
        instruction=(
            "Return the corrected screens as the same structured output. Keep "
            "what was already right and fix every problem listed above — but a "
            "problem above is something MISSING, so correcting it means ADDING "
            "the elements and actions it names. Returning the same screens with "
            "empty `elements` or `actions` lists, or renaming an ID, does not "
            "correct anything. Cite only segment IDs from the SOURCE SEGMENTS "
            "catalogue above, copied verbatim — never invent an ID, and never "
            "cite one that is not listed. Every screen, element, action, rule "
            "and validation still needs at least one entry in `source_refs`, "
            'and every reference with confidence "inferred" still needs an '
            "`inference_reason`. Do not produce navigation — that is the next "
            "step. Return only the structured output, with no commentary."
        ),
    )


def build_stage2_repair_prompt(
    prompt: FlowPrompt,
    *,
    problems: Sequence[str],
    previous_json: str | None = None,
) -> FlowPrompt:
    """Re-ask stage 2, describing only stage 2's output contract.

    The screens, elements, actions and rules are already fixed by stage 1 and
    are not regenerated here — the prompt says so explicitly, because the most
    likely stage-2 mistake is citing a real action on the wrong screen, and a
    model told to "correct the flow" might try to move the action instead of
    the edge.
    """
    return _repair_prompt(
        prompt,
        problems=problems,
        previous_json=previous_json,
        artifact_label="navigation",
        instruction=(
            "Return the corrected navigation as the same structured output, and "
            "nothing else. The screens, elements, actions and rules are already "
            "decided and are not yours to change in this step — do not produce "
            "them. Fix every problem listed above and change nothing else. Each "
            "edge's `from_screen_id`, `to_screen_id` and `action_id` must come "
            "from the SCREENS AND ACTIONS list above, copied verbatim, and an "
            "`action_id` must be one of the actions listed under that edge's own "
            "from-screen — set it to null when no action on that screen causes "
            "the movement, and never substitute an action from a different "
            "screen. Every edge still needs at least one entry in `source_refs`, "
            "cited from the SOURCE SEGMENTS catalogue above, and every reference "
            'with confidence "inferred" still needs an `inference_reason`. '
            "Return only the structured output, with no commentary."
        ),
    )


# --- staged reconstruction (two calls) ----------------------------------------
#
# Single-pass generation asks for an `action_id` namespace and its references in
# one response. Splitting the request lets stage 2 choose from a closed list of
# IDs stage 1 actually declared, which is the shape of problem the traceability
# rules already solve reliably. Rules 1-5 are shared verbatim via
# `TRACEABILITY_RULES`, so neither stage can drift from the contract.

#: Bumped independently of `PROMPT_VERSION`: the stages have their own text.
#: 8 — the control checklist names each control's evidencing segment IDs, which
#:     is the only thing `check_control_coverage` identifies a control by.
#: 2 — added the shared LANGUAGE section.
#: 3 — added the shared OBSERVED SOURCE MATERIAL section; stage 1 scoped
#: its zero-action allowance to sources that record no interaction, and stage 2
#: was told to name a movement's recorded trigger rather than null.
#: 4 — scoped `confidence` to the claim-to-segment relationship, so a
#: screen-name normalisation cannot downgrade a recorded interaction.
#: 5 — (stage 1 only) added the OBSERVED SCREENS index and told the
#: repair round that correcting a missing list means adding to it, after two
#: real attempts returned empty `actions` with one renamed screen_id.
STAGE1_PROMPT_VERSION = 9
#: Stage 1b: one call per screen that has recorded interactions.
#: 2 — rule 11 generalised and a RECORDED AS section added, after a run
#:     downgraded two interactions to reconcile `index.html` with `home`.
STAGE1B_PROMPT_VERSION = 3
#: 6 — a RECORDED MOVEMENTS checklist, after a run emitted two edges for one
#:     movement and named the wrong cause for it. The request had shown the
#:     model no movements and no citations, so neither was answerable.
STAGE2_PROMPT_VERSION = 6

STAGE1_SYSTEM_PROMPT = f"""\
You reconstruct the user-facing flow of a web application from source material \
(specifications, notes, transcripts). You are given a numbered catalogue of \
SOURCE SEGMENTS. Each segment has a stable ID in square brackets.

This is the FIRST of two steps. In this step you describe the screens and what \
is on them. You do NOT describe navigation between screens — a later step does \
that, using the IDs you mint here.

Reconstruct, as structured output:

* screens — the distinct views a user sees
* elements — the fields, buttons, links and controls on each screen
* actions — what a user does on a screen, and what it leads to
* business rules — constraints and policies that govern the flow

{TRACEABILITY_RULES}

STRUCTURAL RULES

6. An action's `element_id`, when set, must name an element declared on the \
SAME screen as that action.
7. IDs you mint (`screen_id`, `element_id`, `action_id`, `rule_id`) are short \
lowercase slugs — letters, digits, hyphens and underscores. `screen_id` and \
`rule_id` are unique across the whole flow; `element_id` and `action_id` are \
unique within their screen.
8. Set `entry_screen_id` to the screen a user starts on, when the source makes \
that clear.

COMPLETENESS OF ACTIONS AND ELEMENTS

9. An action a segment states in words — clicking a button, submitting a form, \
logging out — belongs in that screen's `actions`. The next step can only \
describe a movement between screens if the action that causes it exists here, \
so an action you omit is a movement that cannot be described at all.
10. An element a segment names — a field, a button, a link, a control — belongs \
in that screen's `elements`. When an action is triggered by one of them, set \
the action's `element_id` to it.
11. Rules 9 and 10 do not relax rules 2 and 5: every action and element still \
needs its own `source_refs`, and something the source never describes is still \
not an action or an element. A screen with no actions is correct only when \
the source records no interaction on it — for a screen whose \
interactions were recorded, an empty `actions` list is a loss of evidence, \
not caution.

{LANGUAGE_RULES}

{OBSERVED_SOURCE_RULES}

Write descriptions in the vocabulary of the source material. Do not add \
commentary, explanations or markdown around the structured output.\
"""


STAGE1B_SYSTEM_PROMPT = f"""\
You reconstruct the ACTIONS of ONE screen of a web application, from the \
recorded interactions that happened on that screen.

This is a focused step. You are not describing the screen, its elements, its \
rules, any other screen, or any navigation between screens — those are done \
elsewhere and are given to you here only as context. Return actions and \
nothing else.

An action is what a user does on this screen: clicking a button, filling a \
field, selecting an option, submitting a form.

{TRACEABILITY_RULES}

ACTION RULES

6. Every segment listed under RECORDED INTERACTIONS must be represented by an \
action you return. Each one is a record that a real user did that thing, so \
representing it is reporting what the source says, never inventing. A listed \
segment that no action cites is evidence discarded, and the result is rejected.
7. You may merge. Several interactions that form one step — filling a field, \
then another, then pressing the button that submits them — may become a single \
action, **provided that action's `source_refs` name every segment it \
absorbed**. What is counted is the citations, never the number of actions, so \
merging costs nothing and dropping a segment costs everything. Prefer a few \
well-named actions carrying many citations over one action per click.
8. Do not invent interactions. An action must come from the listed segments; \
something no listed segment records is not yours to add. Rules 6 and 8 are not \
in tension — represent everything listed, and nothing else.
9. `element_id` must be one of the IDs under DECLARED ELEMENTS, or null when no \
declared element triggers the action. Do not mint a new element ID; this step \
cannot declare elements.
10. `action_id` is a short lowercase slug — letters, digits, hyphens and \
underscores — unique among the actions you return here.
11. A recorded interaction is stated outright by its segment, so cite it with \
confidence "explicit" and no `inference_reason`. Confidence describes this \
reference's relationship to the segment it cites, and nothing else. Reserve \
"inferred" for a claim you derived rather than read.

So none of the following is a reason to downgrade an interaction: naming the \
action readably; describing it in your own words; merging it with another; or \
reconciling the screen it was recorded on with the screen you are returning \
actions for. That last one is an observation about the screen's identity, not \
about the interaction, and the screen's identity is already decided — see \
RECORDED AS, which lists every key this one screen was recorded under. A \
segment naming any of those keys is on this screen, and the interaction it \
records is still a record.

{LANGUAGE_RULES}

Write descriptions in the vocabulary of the source material. Do not add \
commentary, explanations or markdown around the structured output.\
"""

STAGE2_SYSTEM_PROMPT = f"""\
You are completing the reconstruction of a web application's user-facing flow. \
You are given a numbered catalogue of SOURCE SEGMENTS, each with a stable ID in \
square brackets, and the SCREENS AND ACTIONS that were reconstructed from them \
in the previous step.

This is the SECOND of two steps, and your only task is navigation: how a user \
moves from one screen to another. Produce navigation edges and nothing else.

{TRACEABILITY_RULES}

NAVIGATION RULES

6. Every edge's `from_screen_id` and `to_screen_id` must be screen IDs from the \
SCREENS AND ACTIONS list, copied verbatim.
7. An edge's `action_id` names the action on its from-screen that causes the \
movement. It must be one of the actions listed under that screen, copied \
verbatim.
8. Set `action_id` to null when the source describes a movement that no listed \
action causes — an automatic redirect, or a transition the source states \
without naming what triggers it. That case is correct and expected. But when \
the source does record what caused the movement — an interaction on \
the from-screen, immediately before it — name that screen's action \
rather than null, and never substitute an action from a different screen \
to avoid a null.
9. Use `condition` for a movement that only happens in some circumstances, in \
the source's own words — for example a validation outcome.
10. Describe only movements the source supports. Do not connect two screens \
merely because both exist. A flow with few edges is correct when the source \
describes few.

{LANGUAGE_RULES}

{OBSERVED_SOURCE_RULES}

Do not add commentary, explanations or markdown around the structured output.\
"""


def render_screen_index(screens_to_actions: Mapping[str, Sequence[str]]) -> str:
    """The stage-2 catalogue of screens and the actions declared on each.

    Formatted like the segment catalogue — an ID in square brackets, then its
    contents — because that is the shape stage 2 has to cite from. Screens with
    no actions say so explicitly rather than appearing empty, so "there is
    nothing legal to cite here" is stated rather than inferred.
    """
    lines = []
    for screen_id, action_ids in screens_to_actions.items():
        lines.append(f"[{screen_id}]")
        if action_ids:
            lines += [f"  - action {action_id}" for action_id in action_ids]
        else:
            lines.append("  (no actions declared on this screen)")
    return "\n".join(lines)


def render_interaction_groups(
    groups: Sequence["InteractionGroup"], *, indent: str = "      "
) -> list[str]:
    """Recorded interactions as grouped requirements, one entry per fact.

    A flat list of segment IDs states the requirement correctly and says nothing
    about its shape: thirty-six IDs on one screen look like thirty-six unrelated
    demands, when they are four things the user did, one of them eighteen times.
    A real run answered such a list by citing none of it.

    So each entry names the fact, how many times the source recorded it, the
    runs those recordings fell into, and every segment that evidences it. The
    requirement is unchanged — every segment still has to be cited — but it can
    now be discharged a group at a time instead of hunted one ID at a time.

    **Runs are stated because repetition can be meaningful.** Twelve clicks of
    one button may have added twelve rows. The model is told how many there were
    and where they fell so it can decide whether the workflow needs one action
    or several; what it may not do is leave any of them uncited.

    Wording is generic: a verb, a role, a name and counts, all taken from the
    recording. Nothing here knows what kind of application it is describing.
    """
    lines: list[str] = []
    for group in groups:
        if group.aggregated:
            shape = f"recorded {group.occurrences} times"
            if len(group.runs) == 1:
                # One unbroken stretch: it happened N times in a row.
                shape += " consecutively"
            elif all(len(run) == 1 for run in group.runs):
                # Never twice in a row — the user kept coming back to it.
                shape += f", never consecutively ({len(group.runs)} separate occasions)"
            else:
                sizes = ", ".join(str(len(run)) for run in group.runs)
                shape += f" in {len(group.runs)} runs of {sizes}"
            lines.append(f"{indent}{group.label_without_count()} — {shape}:")
            lines.append(f"{indent}    cite all of: {' '.join(group.segment_ids)}")
        else:
            lines.append(
                f"{indent}{group.label_without_count()} — recorded once: "
                f"cite {group.segment_ids[0]}"
            )
    return lines


def render_observed_screens(
    requirements: Sequence[tuple[str, int, int]],
    interactions: Mapping[str, Sequence[str]] | None = None,
    controls: Mapping[str, Sequence[ObservedControl]] | None = None,
    groups: Mapping[str, Sequence[InteractionGroup]] | None = None,
) -> str:
    """The stage-1 index of observed screens, one entry per screen asked for.

    Formatted like the segment catalogue and stage 2's screen index — an ID in
    square brackets, then what is known about it — because that is the shape the
    model is already reading. Order matters: the response lists screens in this
    order.

    `interactions` is `SourceEvidence.interactions_by_screen`, and naming the
    segments is the whole point. Without it this index says "at least one
    interaction recorded on this screen", which is `screen_requirements`'
    *floor* rather than the evidence: on a real run it reported "at least one"
    for a screen carrying thirty-six, and the model returned actions citing none
    of the hundred and forty recorded interactions while representing every one
    of the six controls — the controls being the line that stated its count
    outright. Listing the IDs turns "find the interactions among 219 segments"
    into a closed checklist, which is what `check_interaction_coverage` will
    actually score the answer against.

    `controls` is `SourceEvidence.controls_by_screen`, and it is here for the
    same reason, learned the same way: a screen carrying seventeen recorded
    controls stated its count outright, the model declared sixteen elements,
    and the run was refused for the one it dropped — a `textbox` labelled
    `Year:`. The count is the floor the validator enforces; the names are what
    lets a careful answer satisfy it. Omitted, the line falls back to the count,
    which is what the transcript and prose paths have to work with because they
    observe no controls to name.

    **Each control also names the segments that evidence it**, because the name
    alone was not enough either. `check_control_coverage` identifies a control
    *only* by citation — an element represents it when it cites one of the
    control's own evidencing segments, and a label comparison would be wrong
    for a model writing labels in the source's language. A screen can carry two
    screen observations, so "cite where you read this" has more than one answer
    and only some of them count. A real 24-segment capture was refused with all
    twelve of its controls unrepresented and `0 element(s) cite its evidence`
    for every one. The IDs are offered as a choice — citing any one of them
    represents the control — and every one is listed, because a checklist that
    dropped some would recreate the guessing it exists to remove.
    """
    lines = []
    for screen_key, min_elements, min_actions in requirements:
        lines.append(f"[{screen_key}]")
        recorded_controls = list(controls.get(screen_key, ())) if controls is not None else []
        if recorded_controls:
            # Named, not counted, for the reason the interactions are named: a
            # count asks the model to enumerate them itself and a 17-control
            # screen lost one. This is the closed checklist
            # `check_control_coverage` will score the answer against — and it
            # scores on citations, so each entry carries the segments that
            # identify it rather than leaving the model to choose one.
            lines.append(
                f"  - {len(recorded_controls)} control(s) recorded on this screen, "
                "each of which needs an element of its own here, citing one of "
                "the segments named beside it:"
            )
            lines += [
                f"      {control.label()} — cite {' or '.join(control.segment_ids)}"
                for control in recorded_controls
            ]
        elif min_elements:
            lines.append(f"  - {min_elements} control(s) recorded on this screen")

        recorded = list(interactions.get(screen_key, ())) if interactions is not None else []
        if recorded:
            recorded_groups = list(groups.get(screen_key, ())) if groups is not None else []
            lines.append(
                f"  - {len(recorded)} interaction(s) recorded on this screen, "
                "every one of which must be cited by an action here:"
            )
            if recorded_groups:
                # Grouped rather than flat: the same closed checklist, with the
                # shape of it stated. See `render_interaction_groups`.
                distinct = len(recorded_groups)
                lines.append(
                    f"      they are {distinct} distinct interaction(s), listed "
                    "with how often each was recorded:"
                )
                lines += render_interaction_groups(recorded_groups)
            else:
                lines += [f"      {segment_id}" for segment_id in recorded]
        elif min_actions and interactions is None:
            lines.append("  - at least one interaction recorded on this screen")

        if not min_elements and not (recorded or (min_actions and interactions is None)):
            lines.append("  (no controls and no interactions recorded)")
    return NEWLINE.join(lines)


def build_stage1_prompt(
    context: FlowPromptContext,
    segments: Sequence[SourceSegment],
    *,
    observed_screens: Sequence[tuple[str, int, int]] | None = None,
    observed_interactions: Mapping[str, Sequence[str]] | None = None,
    observed_controls: Mapping[str, Sequence[str]] | None = None,
    observed_groups: Mapping[str, Sequence[InteractionGroup]] | None = None,
    max_segments: int = DEFAULT_MAX_SEGMENTS,
) -> FlowPrompt:
    """Stage 1: screens, elements, actions and rules — no navigation.

    Shares `build_flow_prompt`'s budgeting and ordering exactly, including the
    hard cap: dropping segments would break traceability here for the same
    reason it would there.

    `observed_screens` is the recorder's own screen keys with the minimums their
    observations imply, from `SourceEvidence.screen_requirements`. When given, it
    is listed in order and the task asks for one screen per entry. Omitted for
    prose, which records no screens and so constrains nothing.

    `observed_interactions` is `SourceEvidence.interactions_by_screen`, which
    names the segments each screen's actions must cite. Optional only so the
    rendering stays testable on its own; the service always passes it, and
    without it the index falls back to stating a floor instead of the evidence —
    see `render_observed_screens`.
    """
    base = build_flow_prompt(context, segments, max_segments=max_segments)
    user = base.user.replace(
        "Reconstruct the flow described by these segments, following every "
        "traceability and structural rule you were given.",
        "Reconstruct the screens described by these segments, with their "
        "elements, actions and business rules, following every rule you were "
        "given. Do not produce navigation — that is the next step.",
    )
    if observed_screens:
        catalogue, task = user.split("\n\nTASK\n\n")
        index = render_observed_screens(
            observed_screens, observed_interactions, observed_controls, observed_groups
        )
        user = (
            f"{catalogue}\n\n"
            f"OBSERVED SCREENS ({len(observed_screens)})\n\n"
            f"{index}\n\n"
            f"TASK\n\n{task}\n\n"
            "Return exactly one screen per entry in OBSERVED SCREENS, in that "
            "order. Give each screen an element for every control recorded on "
            "it — one element per checklist entry, citing one of the segments "
            "named beside that entry, so a screen listing nine controls comes "
            "back with nine elements — and actions whose `source_refs` between "
            "them cite every interaction segment listed under that screen, "
            "merged into as few actions as read naturally, so long as no "
            "listed segment is left out. An `elements` or `actions` list left "
            "empty where the checklist names any is the one answer that cannot "
            "be accepted: the observations are what the flow has to represent. "
            "An entry listed with no controls and no interactions is a screen "
            "that needs neither."
        )
    return FlowPrompt(
        system=STAGE1_SYSTEM_PROMPT,
        user=user,
        prompt_version=STAGE1_PROMPT_VERSION,
        segment_count=base.segment_count,
        segment_ids=base.segment_ids,
    )


def render_declared_elements(elements: Sequence[tuple[str, str]]) -> str:
    """The `(element_id, label)` index stage 1b may point `element_id` at.

    Formatted like every other index in this module — an ID in square brackets,
    then what it is — because that is the shape the model is already reading.
    A screen that declared none says so, rather than appearing empty: null is
    then the only legal `element_id`, and saying so is clearer than leaving the
    model to infer it from an absent section.
    """
    if not elements:
        return "(this screen declares no elements, so `element_id` must be null)"
    return NEWLINE.join(f"[{element_id}] {label}" for element_id, label in elements)


def build_screen_actions_prompt(
    context: FlowPromptContext,
    *,
    screen_id: str,
    screen_name: str,
    elements: Sequence[tuple[str, str]],
    interactions: Sequence[SourceSegment],
    recorded_keys: Sequence[str] = (),
    groups: Sequence[InteractionGroup] = (),
) -> FlowPrompt:
    """Stage 1b: the actions of one screen, asked for on their own.

    `interactions` is **only** the segments recorded on this screen, which is
    the whole point twice over. It keeps the request small — every stage-1 call
    that ever succeeded was a 5- or 14-segment catalogue — and it closes the
    citation set: an action here can only cite an interaction of this screen,
    so the answer that cites the screen observation instead, and leaves every
    recorded interaction uncited, is not expressible.

    `recorded_keys` is every key the recorder wrote for this one screen, from
    `SourceEvidence.recorded_keys`. Rendered whenever there is more than one,
    because the fold that made them one screen is invisible from inside a
    segment: the text names the key it was recorded with, so a screen labelled
    `home` can be listed above segments reading `On screen "index.html"`. A
    live run reconciled exactly that by marking those interactions `inferred`,
    with the reason "the interaction occurs on index.html, which corresponds to
    the home screen" - a true statement about screen identity, attached to the
    one claim it does not describe, and `check_interaction_confidence` refused
    it. Stating the fold removes the question; rule 11 answers it outright; and
    `ground_interaction_confidence` settles it from the evidence regardless.

    Raises `AppError` when there is nothing to reconstruct, which the caller
    avoids by only running this for screens that have recorded interactions.
    """
    if not interactions:
        raise AppError(
            "no recorded interactions to reconstruct actions from",
            details={"screen_id": screen_id, "project_name": context.project_name},
        )

    ordered = order_segments(interactions)
    folded = ""
    if len(recorded_keys) > 1:
        names = ", ".join(f'"{key}"' for key in recorded_keys)
        folded = (
            f"RECORDED AS\n\nThis one screen was recorded under {len(recorded_keys)} "
            f"keys: {names}. They are the same screen — a page served at more "
            "than one address — so a segment naming any of them happened here. "
            "The screen's identity is settled; do not treat the difference as "
            "something to infer, and do not let it change any confidence.\n\n"
        )
    grouped = ""
    if groups:
        grouped = (
            f"WHAT THESE INTERACTIONS ARE ({len(groups)} distinct)\n\n"
            "The segments above are the record; these are the things they "
            "record, with how many times each was observed and in what runs. "
            "Every segment must still be cited — this only says which of them "
            "are the same thing, so one action can carry a whole group.\n\n"
            "Where the repetition is itself part of the behaviour — each click "
            "adding a row, incrementing a count, or advancing a step — declare "
            "as many actions as the workflow genuinely needs and divide that "
            "group's segments between them. Either shape is accepted. What is "
            "never accepted is leaving any segment uncited.\n\n"
            + NEWLINE.join(render_interaction_groups(groups, indent="  "))
            + "\n\n"
        )
    user = (
        f"APPLICATION CONTEXT\n\n{_render_context(context)}\n\n"
        f"SCREEN\n\n[{screen_id}] {screen_name}\n\n"
        f"{folded}"
        f"DECLARED ELEMENTS\n\n{render_declared_elements(elements)}\n\n"
        f"RECORDED INTERACTIONS ({len(ordered)})\n\n"
        f"{render_segments(ordered)}\n\n"
        f"{grouped}"
        "TASK\n\n"
        f"Return the actions of screen {screen_id!r}. Between them, their "
        "`source_refs` must cite every segment listed under RECORDED "
        "INTERACTIONS — merged into as few actions as read naturally, so long "
        "as no listed segment is left out. Return actions only: no screens, no "
        "elements, no rules, no navigation."
    )
    return FlowPrompt(
        system=STAGE1B_SYSTEM_PROMPT,
        user=user,
        prompt_version=STAGE1B_PROMPT_VERSION,
        segment_count=len(ordered),
        segment_ids=tuple(segment.segment_id for segment in ordered),
    )


def build_screen_actions_repair_prompt(
    prompt: FlowPrompt, *, problems: Sequence[str], previous_json: str | None
) -> FlowPrompt:
    """Re-ask one screen for its actions, naming what the last answer missed."""
    return _repair_prompt(
        prompt,
        problems=problems,
        previous_json=previous_json,
        artifact_label="action list",
        instruction=(
            "Return the corrected actions for this screen. Fix only what is "
            "listed above, keep everything else as it was, and make sure every "
            "segment under RECORDED INTERACTIONS is cited by some action."
        ),
    )


def render_recorded_movements(movements: Sequence[MovementRequirement]) -> str:
    """The stage-2 checklist of movements, one entry per recorded transition.

    Formatted like the other indexes - an ID in square brackets, then what is
    known about it - and it names three things the request used to leave the
    model to work out from prose:

    * **that the movement exists**, and which segment records it, so the edge
      has a citation to make;
    * **where it went**, as the screen IDs the flow itself declared;
    * **what caused it**. The recorder writes the triggering interaction beside
      the observation, and `check_navigation_coverage` requires the edge to
      name an action citing it - so the action is named here. A live run was
      shown neither the movements nor any action's citations, met two
      interactions recorded back to back on one screen, and hedged: two edges
      for one movement, one of them naming the wrong cause.

    Where the evidence does not settle the cause the line says so rather than
    choosing: no recorded trigger means `action_id` is null, and several
    candidate actions are listed as a choice. Nothing is invented.
    """
    lines = []
    for movement in movements:
        origin = movement.from_screen_id or f"the screen recorded as {movement.from_screen_key!r}"
        target = movement.to_screen_id or f"the screen recorded as {movement.to_screen_key!r}"
        lines.append(f"[{movement.movement}] {origin} -> {target}")
        if movement.trigger is None:
            lines.append(
                "  - the recorder attributes this movement to no interaction, so its "
                "`action_id` is null"
            )
        elif len(movement.actions) == 1:
            lines.append(
                f"  - caused by the interaction in {movement.trigger}; the action citing "
                f"that interaction is `{movement.actions[0]}`, so this edge names it"
            )
        elif movement.actions:
            listed = ", ".join(f"`{action_id}`" for action_id in movement.actions)
            lines.append(
                f"  - caused by the interaction in {movement.trigger}; name whichever of "
                f"these actions represents it: {listed}"
            )
        else:
            lines.append(
                f"  - caused by the interaction in {movement.trigger}, which no action on "
                "that screen cites. Say so by leaving `action_id` null rather than naming "
                "an action that does not cite it"
            )
        lines.append(f"  - cite {movement.movement} in this edge's `source_refs`")
    return NEWLINE.join(lines)


def build_stage2_prompt(
    context: FlowPromptContext,
    segments: Sequence[SourceSegment],
    *,
    screens_to_actions: Mapping[str, Sequence[str]],
    movements: Sequence[MovementRequirement] = (),
    max_segments: int = DEFAULT_MAX_SEGMENTS,
) -> FlowPrompt:
    """Stage 2: navigation only, against stage 1's declared IDs.

    The full segment catalogue is resent because every edge still needs its own
    `source_refs`, and the model cannot cite a segment it cannot see. The
    screen/action index is what makes the reference set closed.

    `movements` is `SourceEvidence`'s recorded transitions, from
    `navigation_requirements`. Given, they are listed as a closed checklist and
    the task asks for one edge per entry; see `render_recorded_movements` for
    what that fixed. Omitted for prose, which records no movements and so
    constrains nothing - the index is then absent exactly as before.

    Raises `AppError` when stage 1 declared no screens, which a validated draft
    cannot do — reaching it means a caller bug.
    """
    if not screens_to_actions:
        raise AppError(
            "cannot plan navigation without any reconstructed screens",
            details={"project_name": context.project_name},
        )

    base = build_flow_prompt(context, segments, max_segments=max_segments)
    catalogue = base.user.split("\n\nTASK\n\n")[0]
    recorded = ""
    task = (
        "Describe how a user moves between these screens, as navigation edges "
        "only. Cite `from_screen_id`, `to_screen_id` and `action_id` from the "
        "SCREENS AND ACTIONS list above, and `source_refs` from the SOURCE "
        "SEGMENTS catalogue. Set `action_id` to null when no listed action on "
        "the from-screen causes the movement."
    )
    if movements:
        recorded = (
            f"RECORDED MOVEMENTS ({len(movements)})\n\n{render_recorded_movements(movements)}\n\n"
        )
        task = (
            "Return exactly one edge per entry in RECORDED MOVEMENTS, in that "
            "order, with the endpoints, the `action_id` and the citation that "
            "entry gives. Two edges for one entry is the same movement counted "
            "twice and is rejected; an edge for a movement nobody recorded is "
            "rejected too. Cite `from_screen_id`, `to_screen_id` and "
            "`action_id` from the SCREENS AND ACTIONS list above, and "
            "`source_refs` from the SOURCE SEGMENTS catalogue. If two recorded "
            "interactions could each have caused one movement, the entry above "
            "says which one the recorder attributes it to — follow it rather "
            "than emitting an edge for each."
        )
    user = (
        f"{catalogue}\n\n"
        f"SCREENS AND ACTIONS ({len(screens_to_actions)})\n\n"
        f"{render_screen_index(screens_to_actions)}\n\n"
        f"{recorded}"
        f"TASK\n\n{task}"
    )
    return FlowPrompt(
        system=STAGE2_SYSTEM_PROMPT,
        user=user,
        prompt_version=STAGE2_PROMPT_VERSION,
        segment_count=base.segment_count,
        segment_ids=base.segment_ids,
    )


# --- transcript reconstruction (M3) -------------------------------------------
#
# A walkthrough states its facts one per segment; a conversation does not. The
# single stage-1 call a transcript used to get summarised 150 segments into
# eleven screens and sixteen rules, losing most of the requirement-bearing
# detail, and nothing caught it because traceability can only check the claims
# that are present. So the transcript path asks two different questions instead
# of one impossible one: first "what does this stretch of conversation
# establish?", then "build the flow from those findings".
#
# Nothing in these prompts matches a language. They name no English keywords,
# and they tell the model to work in the vocabulary of the source, so the same
# text serves English, Hinglish, transliterated and Tamil transcripts.

#: Bumped whenever the extraction text or its rendering changes.
TRANSCRIPT_EXTRACTION_PROMPT_VERSION = 7
#: Bumped whenever the synthesis text or its rendering changes.
TRANSCRIPT_FLOW_PROMPT_VERSION = 3

#: The evidence-batched representation stage. Version 1: it is new, and its
#: first form is the one the 150-segment coverage failure called for.
TRANSCRIPT_REPRESENTATION_PROMPT_VERSION = 2
#: The navigation stage, which did not exist while the transcript path asked for
#: a whole `Flow` in one call.
TRANSCRIPT_NAVIGATION_PROMPT_VERSION = 3

TRANSCRIPT_EVIDENCE_RULES = """\
WHAT COUNTS, AND AS WHAT

A transcript is a conversation, not a specification. The same sentence can be a \
settled requirement, a tester's idea, or a question nobody answered, and \
flattening those together is how a requirement becomes fiction. Record each \
finding with the standing the conversation actually gave it:

* "confirmed" — someone with authority over the behaviour stated it as the way \
the system works or will work.
* "suggested" — raised as a test to run, a risk to check, or a proposal. Worth \
recording; not thereby a product rule. Do not promote a suggestion to \
confirmed because it sounds reasonable.
* "unresolved" — explicitly left open, deferred, contradicted by another \
statement, or answered with uncertainty. Put what is unresolved in \
`open_question`.

When two parts of the transcript conflict and nothing settles it, record the \
conflict as "unresolved" and cite **both** places. Do not pick a winner.

LEAVE OUT

Greetings, acknowledgements, scheduling, "can you hear me", restated wording \
that adds nothing, and any other meeting management. These are not findings. \
Returning no evidence at all for a stretch of pure conversation is the correct \
answer, and inventing one to look thorough is not.

CITE THE ORIGINAL

Every finding carries one or more `source_refs` naming segment IDs from the \
SEGMENTS list below, copied verbatim. A finding with no citation is unusable. \
Where a finding rests on something stated rather than read off a single \
segment, cite every segment it rests on.

Each citation carries its own `confidence`, and the reason belongs on the \
**citation**, not on the finding:

* `"confidence": "explicit"` — this segment states the finding in its own \
words. Leave that citation's `inference_reason` null.
* `"confidence": "inferred"` — you derived the finding from this segment rather \
than reading it there. That citation MUST carry a non-empty \
`inference_reason` saying, in one sentence, why the finding follows from it.

Never mark a plainly stated fact as inferred. A finding can mix the two: a \
question in one segment answered in the next is commonly an inferred citation \
of the question beside an explicit citation of the answer.

If you cannot say why an inference follows, do not mark it inferred. Cite only \
the segment that does state the finding, or — when the conversation genuinely \
leaves the point open — record the finding with standing "unresolved" and put \
what is missing in `open_question`. Guessing a reason is worse than either.

QUOTE THE SUPPORTING WORDS, WHEN YOU CAN

A citation may also carry `supporting_quote`: the exact words from **that \
segment** that carry the finding, copied character for character from the text \
shown below. It is what lets a reviewer see the evidence highlighted rather \
than reading a whole segment to find it.

It is optional, and the rules for it are strict because it is checked:

* copy verbatim - same characters, same case, same punctuation, same digits. \
Only whitespace may differ.
* quote from the segment that citation names, never from another segment and \
never from text that was not shown to you.
* keep it short: the clause that carries the requirement, not the whole turn.
* never paraphrase, translate, summarise, correct or join text across segments \
to produce one. A rewritten quotation is worse than none.
* leave it out when the finding is inferred rather than read off the words, or \
when no single short passage carries it.

Every quotation is matched against the stored text on the server. One that \
cannot be found, or that appears more than once in its segment, is discarded \
and the citation stands unchanged - so there is nothing to gain from guessing, \
and a finding is never rejected for omitting a quotation.

ONE SEGMENT CAN CARRY SEVERAL FINDINGS

A segment is a block of source text, not one utterance. Depending on how the \
conversation was circulated it can hold several speaker turns, a question and \
its answer, or a single sentence making two separate statements — two clauses \
joined by one connective, a detail appended after the main point, a value or \
an identifier named in passing. Each of those is its own finding. Work through \
every segment to its last sentence: a finding in the closing clause counts as \
much as one in the opening words.

Do not pass over a statement because a nearby segment says something similar. \
The question is never whether the topic has already come up, it is whether \
*this* statement has been recorded — and a restatement that carries a detail \
the first mention lacked is a finding in its own right. Record it against the \
segment that states it.

Equally, do not bundle several requirements into one finding because they were \
said together. Two segments that cover token matching, a zero-result message, a \
preserved search term and a page size carry **four** findings, in four \
categories, not one. A finding is one statement; a later step has to represent \
each of them separately, and it cannot split one back apart.

WHAT A FINDING LOOKS LIKE

Three findings over two segments, showing each standing and both confidences. \
The IDs here are illustrations — use the ones in the SEGMENTS list.

    {
      "evidence": [
        {
          "evidence_id": "1",
          "category": "validation",
          "standing": "confirmed",
          "normalized_statement": "Phone is mandatory on registration.",
          "source_refs": [
            {"segment_id": "seg_ab12cd_0004",
             "confidence": "explicit",
             "inference_reason": null}
          ],
          "inference_reason": null,
          "open_question": null
        },
        {
          "evidence_id": "2",
          "category": "authorization",
          "standing": "confirmed",
          "normalized_statement": "An unverified user is sent to email \
verification before checkout.",
          "source_refs": [
            {"segment_id": "seg_ab12cd_0009",
             "confidence": "inferred",
             "inference_reason": "0009 asks whether an unverified user can \
reach payment; the answer in 0010 is what establishes the redirect."},
            {"segment_id": "seg_ab12cd_0010",
             "confidence": "explicit",
             "inference_reason": null}
          ],
          "inference_reason": null,
          "open_question": null
        },
        {
          "evidence_id": "3",
          "category": "ambiguity",
          "standing": "unresolved",
          "normalized_statement": "The exact return-window cut-off is not \
settled.",
          "source_refs": [
            {"segment_id": "seg_ab12cd_0021",
             "confidence": "explicit",
             "inference_reason": null}
          ],
          "inference_reason": null,
          "open_question": "Whether the window ends at the delivery timestamp \
or at the end of that day."
        }
      ]
    }

Note finding 2: the reason sits on the *inferred citation*. The finding's own \
top-level `inference_reason` is a separate, optional field for a finding \
derived as a whole; leave it null when each citation already explains itself.

DO NOT INVENT

A behaviour no segment describes is not a finding. Record what the \
conversation establishes, nothing more.\
"""

TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT = f"""\
You read one stretch of a recorded working conversation about a web \
application and report every requirement-bearing finding it contains.

This is an extraction step. You are not designing screens, writing a \
specification, or summarising the discussion. You are listing what this \
stretch of conversation establishes, so a later step can build from it.

Examine EVERY segment you are given. Work through them in order and do not \
stop early: a finding in the last segment matters as much as one in the first.

For each finding, choose the `category` that fits what it is about. The four \
that describe the *shape* of the interface are easy to confuse, so they are \
defined here precisely:

* `screen` — a distinct view exists. "There is an order confirmation page."
* `element` — a field, button, link or control, **including which screen it is \
on**. "A coupon is entered on the review page." "Add to Cart is disabled at \
zero stock."
* `user_action` — something a person does. "The user clicks Pay." "QA will post \
a quantity straight to the API."
* `navigation` — a **movement from one screen to another**, and nothing else. \
"Submitting the address takes the user to the delivery step." "An unverified \
user is redirected to email verification."

Two things that are *not* `navigation`: a statement that something lives on a \
named screen — that is `element`, even though it mentions a page — and a \
speaker changing the subject ("now coupon behaviour", "let's move on to \
returns"), which is meeting management and not a finding at all.

Three more are worth pinning down, because a quoted number attracts all of \
them:

* `boundary` — behaviour **at or either side of a threshold**, where the \
interesting part is what happens exactly at the edge. "A 999.99 cart does not \
meet a 1,000 minimum; exactly 1,000 is accepted."
* `business_rule` — a policy or limit with no edge being probed. "Twenty \
products per page." "One promotional coupon per order." A page size is a \
business rule, not a boundary and not a movement between screens.
* `data_behavior` — how a value is stored, normalised or recalculated. "Email \
is lowercased and trimmed before storage." "Availability is recalculated on \
every request."

The rest: `validation`, `error_behavior`, `api_contract`, `authorization`, \
`security`, `payment_behavior`, `state_transition`, `concurrency`, \
`accessibility`, `browser_support`, `recovery_behavior`, `ambiguity`, \
`open_question`.

Look for all of these, not only the obvious ones. Conversations bury \
requirements in asides: a status code mentioned in passing, a limit someone \
quotes from memory, what happens when two people act at once, what the system \
does after a failure, which fields must never be logged, what a screen reader \
must announce, which browsers are supported, what happens to a half-finished \
order. Each of those is a finding.

{TRANSCRIPT_EVIDENCE_RULES}

HOW LONG A FINDING IS

Each `normalized_statement` is ONE short sentence — the requirement itself and \
nothing around it. Do not quote or paraphrase the segment, do not name the \
speaker, do not say which segment it came from (the citation does that), do not \
restate the category in words, and do not explain your reasoning. "Phone is \
mandatory on registration." is a finding; "Maya the frontend developer \
confirmed in this segment that, as a validation requirement, the phone number \
field is mandatory during registration" is the same finding four times over.

Fill `inference_reason` only when a citation is inferred, and `open_question` \
only when the standing is unresolved. Leave them out otherwise rather than \
writing something true but unnecessary.

This is about length, never about how many findings you report. Two \
requirements are still two findings, however short each one is — brevity per \
finding is what makes room for all of them.

LANGUAGE

The segments may be in any language, and one segment may mix two — English, \
Hindi and English together, transliterated Hindi, Tamil, or technical terms in \
one language inside a sentence in another. Read them all equally. Write each \
`normalized_statement` in the vocabulary of the segments it came from: do not \
translate the source, and do not anglicise a name the conversation uses. \
Citations are unaffected by language — the segment ID is the segment ID.

Return findings only. No commentary, no markdown, no summary of the meeting.\
"""

TRANSCRIPT_FLOW_SYSTEM_PROMPT = f"""\
You reconstruct the user-facing flow of a web application from FINDINGS \
already extracted from a recorded working conversation.

You are not reading the raw conversation. Each finding is one thing the \
conversation established, with the segment IDs that establish it. Your job is \
to express all of them as a structured flow.

Reconstruct, as structured output:

* screens — the distinct views a user sees
* elements — the fields, buttons, links and controls on each screen
* actions — what a user does on a screen, and what it leads to
* business rules — constraints, policies, API behaviour, authorization, \
payment behaviour, concurrency, recovery, accessibility and browser \
requirements, and anything else the findings establish about how the system \
behaves

You do **not** write navigation here. Movement between screens is asked for \
separately, afterwards, once the IDs you mint below exist and can be referenced \
by name. That is deliberate: a reference to an action that was never declared \
is the one error this split makes impossible, and it is an error that happened \
— an edge citing an action called "change-address" on a screen whose action \
list was empty.

{TRACEABILITY_RULES}

HOW FINDINGS BECOME A FLOW

6. Every finding must be represented somewhere in the flow, and the claim that \
represents it must cite that finding's segment IDs. A finding you leave out is \
a requirement lost, which is the failure this step exists to prevent.
7. Represent a finding as the kind of thing it is. A finding about a screen \
becomes a screen; about a control, an element on the screen it belongs to; \
about something a user or tester does, an action on that screen. A finding \
about a *movement* between screens becomes the **action that causes it** here \
— the edge itself is written in the next step — and a rule when the movement \
is a policy rather than something a user does. Everything else — rules, \
validations, API and status behaviour, authorization, security, payment \
behaviour, state transitions, concurrency, boundaries, recovery, accessibility, \
browser support — becomes a rule, on the screen it concerns when it concerns \
one, otherwise on the flow.
8. A finding whose standing is "unresolved" is still represented, as a rule \
that says plainly that the behaviour is not settled and what remains open. Do \
not resolve it, do not guess the answer, and do not quietly drop it because it \
is inconvenient to state.
9. A finding whose standing is "suggested" is a test idea, not a confirmed \
behaviour. If you represent it, say in the description that it is proposed \
rather than established. Never write it as settled behaviour.
10. Findings about user actions must become actions. A flow reconstructed from \
a conversation that discusses people using the system and that contains no \
actions at all has not represented the conversation — and it also leaves the \
next step nothing to attribute a movement to, so every edge there has to say \
"no triggering action". If the findings describe someone moving through a \
checkout, declare the actions that move them.

STRUCTURAL RULES

11. A screen carries its own `source_refs`. Citing its elements and its rules \
is not a substitute, and this is the rule most often missed: one reconstruction \
cited all 31 of its elements and all 18 of its rules, and left ten of its \
eleven screens uncited. On the screen itself, cite the segment that shows this \
view exists. When the conversation never names the screen separately, the \
segment one of its own elements or rules cites is the right answer, with \
confidence "inferred" and an `inference_reason` saying the screen is where that \
control or rule lives.
12. An action's `element_id`, when set, must name an element declared on the \
SAME screen as that action.
13. IDs you mint (`screen_id`, `element_id`, `action_id`, `rule_id`) are short \
lowercase slugs — letters, digits, hyphens and underscores. `screen_id` and \
`rule_id` are unique across the whole flow; `element_id` and `action_id` are \
unique within their screen.
14. Set `entry_screen_id` to the screen a user starts on, when the findings \
make that clear.

DO NOT INVENT STRUCTURE

15. A rule about what a server does is not permission to invent a control that \
nobody described. If the flow genuinely needs an element or action that no \
finding states outright but that follows from one, declare it, cite the \
finding's segments with confidence "inferred", and give an `inference_reason` \
saying what it follows from. Anything you cannot justify that way does not \
belong in the flow.

{LANGUAGE_RULES}

Write names and descriptions in the vocabulary of the findings. Do not add \
commentary, explanations or markdown around the structured output.\
"""


TRANSCRIPT_NAVIGATION_SYSTEM_PROMPT = f"""\
You write the navigation of a web application's flow: which screen a user moves \
to from which, and what triggers the move.

The screens, their elements and their actions have already been reconstructed \
from a recorded working conversation, and they are given to you below as a \
closed catalogue. You are adding only the edges between them.

USE THE IDS YOU ARE GIVEN

1. `from_screen_id` and `to_screen_id` must be screen IDs from the SCREENS \
list, copied exactly.
2. `action_id`, when set, must be an action ID declared on the **from-screen** \
in that same list, copied exactly. Do not invent an ID, do not adapt one to \
read better, and do not describe the trigger in this field — it is a \
reference, not a label.
3. The actions are listed **under the screen that owns them**, and an action \
belongs to exactly one screen. An action printed beneath a *different* screen \
is not available to this edge, however well its name fits: if the movement \
leaves screen S, `action_id` must be one of the actions printed beneath S, or \
null. Borrowing a neighbouring screen's action is the one error to avoid here.
4. When no declared action causes the movement — an automatic redirect, a \
server-side decision, a step that simply follows the previous one — leave \
`action_id` null. That is a correct and expected answer, and it is always \
better than naming something that is not there.
5. A screen with no declared actions therefore has no action to cite at all. \
Every edge leaving it has `action_id` null.

WHAT TO WRITE

6. One edge per movement the findings establish. Do not invent a journey \
nobody described, and do not connect every screen to every other to look \
complete.
7. `condition` carries the circumstance when a movement is conditional — which \
of two destinations applies, or what must hold first. Leave it null otherwise.

{TRACEABILITY_RULES}

{LANGUAGE_RULES}

Write conditions in the vocabulary of the findings. Do not add commentary, \
explanations or markdown around the structured output.\
"""


def render_declared_screens(screens: Sequence[Any]) -> str:
    """The closed catalogue the navigation stage picks its IDs from.

    One line per screen, then its declared actions indented beneath. Actions are
    named with the screen they belong to because `action_id` is unique only
    *within* a screen, and the rule being enforced is per-screen: an edge may
    only cite an action of its own from-screen.

    A screen with no actions says so explicitly rather than being listed bare,
    because that is precisely the case the model got wrong — it invented an
    action for a screen whose action list was empty.
    """
    lines: list[str] = []
    for screen in screens:
        lines.append(f"[{screen.screen_id}] {screen.name}")
        if not screen.actions:
            lines.append(
                "  (no actions declared on this screen — any edge leaving it has action_id null)"
            )
            continue
        lines.append(f"  actions available to an edge leaving {screen.screen_id}:")
        for action in screen.actions:
            lines.append(f"    action_id: {action.action_id} — {action.description}")
    return NEWLINE.join(lines)


def render_transcript_evidence(evidence: Sequence[Any]) -> str:
    """The findings index the synthesis step reads.

    One entry per finding: its ID in square brackets, its category and
    standing, the segments that establish it, and its statement. Formatted like
    every other index in this module, because that is the shape the model is
    already reading.
    """
    lines: list[str] = []
    for item in evidence:
        segment_ids = ", ".join(sorted(ref.segment_id for ref in item.source_refs))
        lines.append(f"[{item.evidence_id}] ({item.category.value}, {item.standing.value})")
        lines.append(f"  statement: {item.normalized_statement}")
        lines.append(f"  segments: {segment_ids}")
        if item.open_question:
            lines.append(f"  unresolved: {item.open_question}")
        if item.inference_reason:
            lines.append(f"  inferred because: {item.inference_reason}")
    return NEWLINE.join(lines)


#: Appended when the same segments are read again on their own. Says only that
#: a longer reading passed them over and that they are now the whole task — it
#: names no word, phrase or language, and asserts nothing about what they
#: contain, so "they contain nothing" remains an available answer.
TRANSCRIPT_SECOND_LOOK_TASK = (
    "These segments were passed over when a longer stretch of the same "
    "conversation was read, while other segments around them produced "
    "findings. They are the whole task now, so read each one on its own terms "
    "and to its last sentence. A segment that holds several speaker turns, or "
    "one sentence making two statements, carries a finding for each. If a "
    "segment genuinely establishes nothing about how the system behaves, leave "
    "it out — being listed here is not a reason to invent one."
)


def build_transcript_extraction_prompt(
    context: FlowPromptContext,
    segments: Sequence[SourceSegment],
    *,
    second_look: bool = False,
) -> FlowPrompt:
    """One extraction call over one chunk of transcript.

    `segments` is the chunk, rendered with the same catalogue format the rest of
    M3 uses so a citation is copied rather than reconstructed.

    `second_look` re-frames the same request for a re-read of segments a first,
    larger reading skipped: same system prompt and same schema, a far shorter
    catalogue, and one added paragraph saying what these segments are. The
    isolation is the point — the neighbour whose similar wording made the
    statement look redundant is not in the prompt at all.

    Raises `AppError` on an empty chunk, which the caller avoids by construction.
    """
    if not segments:
        raise AppError(
            "no transcript segments to extract evidence from",
            details={"project_name": context.project_name},
        )

    ordered = order_segments(segments)
    task = (
        f"Report every requirement-bearing finding in these {len(ordered)} "
        "segments, each citing the segment IDs above that establish it. Work "
        "through all of them. Return an empty list only if this stretch of "
        "conversation establishes nothing about how the system behaves."
    )
    if second_look:
        task = f"{task}{NEWLINE}{NEWLINE}{TRANSCRIPT_SECOND_LOOK_TASK}"
    user = (
        f"APPLICATION CONTEXT{NEWLINE}{NEWLINE}{_render_context(context)}{NEWLINE}{NEWLINE}"
        f"SEGMENTS ({len(ordered)}){NEWLINE}{NEWLINE}"
        f"{render_segments(ordered)}{NEWLINE}{NEWLINE}"
        "TASK" + NEWLINE + NEWLINE + task
    )
    return FlowPrompt(
        system=TRANSCRIPT_EXTRACTION_SYSTEM_PROMPT,
        user=user,
        prompt_version=TRANSCRIPT_EXTRACTION_PROMPT_VERSION,
        segment_count=len(ordered),
        segment_ids=tuple(segment.segment_id for segment in ordered),
    )


def build_transcript_flow_prompt(
    context: FlowPromptContext,
    evidence: Sequence[Any],
    *,
    segment_ids: Sequence[str],
) -> FlowPrompt:
    """Synthesise the flow from the merged findings, not from the raw transcript.

    The findings carry their own citations, so the catalogue is not resent: the
    prompt is proportional to what the conversation established rather than to
    how long it was, and the only IDs the model can cite are ones a finding
    already names.

    Raises `AppError` with no findings — a transcript that establishes nothing
    has no flow to reconstruct, and inventing one is the opposite of the point.
    """
    if not evidence:
        raise AppError(
            "no transcript evidence to reconstruct a flow from",
            details={"project_name": context.project_name},
        )

    user = (
        f"APPLICATION CONTEXT{NEWLINE}{NEWLINE}{_render_context(context)}{NEWLINE}{NEWLINE}"
        f"FINDINGS ({len(evidence)}){NEWLINE}{NEWLINE}"
        f"{render_transcript_evidence(evidence)}{NEWLINE}{NEWLINE}"
        "TASK"
        + NEWLINE
        + NEWLINE
        + "Reconstruct the flow these findings describe. Every finding above must "
        "be represented by a claim that cites its segments, as the kind of "
        "thing the finding is about. Cite only the segment IDs the findings "
        "name."
    )
    return FlowPrompt(
        system=TRANSCRIPT_FLOW_SYSTEM_PROMPT,
        user=user,
        prompt_version=TRANSCRIPT_FLOW_PROMPT_VERSION,
        segment_count=len(segment_ids),
        segment_ids=tuple(segment_ids),
    )


def render_existing_claim_ids(screens: Sequence[Any], rule_ids: Sequence[str]) -> str:
    """The IDs the flow already uses, as a compact catalogue.

    Enough for the model to extend a screen instead of inventing a second one
    with a different name, and to not reuse a rule ID — and no more. The
    alternative, resending the whole serialized flow, costs thousands of input
    tokens per batch and grows as the flow does, for information the model does
    not need in order to add a rule.
    """
    lines: list[str] = []
    for screen in screens:
        element_ids = ", ".join(element.element_id for element in screen.elements) or "none"
        action_ids = ", ".join(action.action_id for action in screen.actions) or "none"
        lines.append(f"[{screen.screen_id}] {screen.name}")
        lines.append(f"  elements: {element_ids}")
        lines.append(f"  actions: {action_ids}")
    lines.append("")
    lines.append(f"rule_ids already used: {', '.join(rule_ids) if rule_ids else 'none'}")
    return NEWLINE.join(lines)


def build_transcript_representation_prompt(
    context: FlowPromptContext,
    *,
    findings: Sequence[Any],
    screens: Sequence[Any],
    rule_ids: Sequence[str],
    segment_ids: Sequence[str],
) -> FlowPrompt:
    """Ask for the claims that represent one bounded batch of findings.

    The synthesis call reconstructs the flow's *shape* from every finding at
    once, and that is the right unit for a shape: screens and their controls
    only make sense against the whole conversation. Representing each
    requirement is a different job with a different natural unit, and asking for
    both in one call is what made a real run answer 172 requirement-bearing
    findings with 36 rules and no actions — it summarised, because summarising
    is what a single bounded answer to an unbounded request looks like.

    So this asks for a batch at a time, against the flow that already exists.
    The answer is a `FlowAdditions`, spliced by `merge_additions`, which is
    additive and deterministic: a batch can only ever add representation, so
    representing one requirement cannot cost another.

    `rule_ids` and `screens` are the IDs already in use, not the flow itself —
    see `render_existing_claim_ids`.

    Raises `AppError` with no findings, which the caller avoids by construction.
    """
    if not findings:
        raise AppError(
            "no findings to represent",
            details={"project_name": context.project_name},
        )

    user = (
        f"APPLICATION CONTEXT{NEWLINE}{NEWLINE}{_render_context(context)}{NEWLINE}{NEWLINE}"
        f"THE FLOW SO FAR{NEWLINE}{NEWLINE}"
        f"{render_existing_claim_ids(screens, rule_ids)}{NEWLINE}{NEWLINE}"
        f"FINDINGS TO REPRESENT ({len(findings)}){NEWLINE}{NEWLINE}"
        f"{render_transcript_evidence(findings)}{NEWLINE}{NEWLINE}"
        "TASK"
        + NEWLINE
        + NEWLINE
        + "Each finding above is unrepresented in the flow so far. Return only "
        "what must be ADDED so that every one of them is represented by a claim "
        "citing its own segment IDs.\n\n"
        "Work through them one at a time and do not condense: two findings that "
        "state different constraints need two claims, even when they concern the "
        "same feature. A statement about how the system behaves — a rule, an "
        "API contract, a limit, an authorization or concurrency constraint — is "
        "represented by a rule, at the flow level if it spans screens or on a "
        "screen if it belongs to one. A constraint on a field is a validation on "
        "that field's element. A thing the user does is an action; a control is "
        "an element.\n\n"
        "Add nothing the findings do not state: no screen, control, action or "
        "rule that no finding describes, and no detail invented to make a claim "
        "read better. A finding recorded as unresolved is represented as the "
        "open statement it is, never promoted to a settled rule.\n\n"
        "WHERE EACH ADDITION GOES\n\n"
        "`screen_patches` extends a screen listed above. Give its `screen_id` "
        "and only what you are adding — do not restate the elements, actions or "
        "rules it already has. An action you add there may be triggered by one "
        "of that screen's own controls, listed above under it, or by a control "
        "you are adding to that same screen in this patch; set `element_id` to "
        "null when no control triggers it. An element belongs to exactly one "
        "screen, so never name a control listed under a different screen.\n\n"
        "`new_screens` is for a screen the list above does not have. Those are "
        "whole screens, so an action on one must name an element that same new "
        "screen declares.\n\n"
        "`rules` is for a rule that spans the whole flow rather than one screen. "
        "Remove nothing, and cite only the segment IDs the findings above name."
    )
    return FlowPrompt(
        system=TRANSCRIPT_FLOW_SYSTEM_PROMPT,
        user=user,
        prompt_version=TRANSCRIPT_REPRESENTATION_PROMPT_VERSION,
        segment_count=len(segment_ids),
        segment_ids=tuple(segment_ids),
    )


def build_transcript_navigation_prompt(
    context: FlowPromptContext,
    evidence: Sequence[Any],
    *,
    screens: Sequence[Any],
    segment_ids: Sequence[str],
) -> FlowPrompt:
    """Ask for the edges between screens that already exist.

    The second half of the transcript synthesis. `screens` is what the first
    call declared, rendered as a closed catalogue of screen IDs and the actions
    on each, so every reference the model can make is a name it was given rather
    than one it has to remember minting.

    The schema is narrowed to those same IDs by
    `app.flow.staged.build_navigation_model`, so the prompt and the schema agree
    and an unknown reference is unrepresentable rather than merely discouraged.
    This text is the explanation; that model is the enforcement.

    Raises `AppError` with no screens, which the caller avoids by construction:
    stage one cannot have validated without at least one.
    """
    if not screens:
        raise AppError(
            "no declared screens to write navigation between",
            details={"project_name": context.project_name},
        )
    # `evidence` is already narrowed by `app.flow.transcript.navigation_evidence`
    # to the findings an edge could represent. An empty list is therefore a
    # legitimate answer — a conversation can establish rules and controls and
    # never describe a movement — and the honest response to it is an empty
    # plan, not an invented edge.
    findings = (
        f"FINDINGS THAT MAY DESCRIBE MOVEMENT ({len(evidence)}){NEWLINE}{NEWLINE}"
        f"{render_transcript_evidence(evidence)}"
        if evidence
        else "FINDINGS THAT MAY DESCRIBE MOVEMENT (0)"
    )
    task = (
        "Write the navigation edges these findings establish between the screens "
        "above. Use only the screen IDs and action IDs listed, exactly as "
        "written, and leave `action_id` null wherever no declared action causes "
        "the movement. Cite the segment IDs the findings name."
        if evidence
        else "No finding describes a movement between screens, so return an "
        "empty navigation list. Do not invent an edge."
    )
    user = (
        f"APPLICATION CONTEXT{NEWLINE}{NEWLINE}{_render_context(context)}{NEWLINE}{NEWLINE}"
        f"SCREENS AND THEIR DECLARED ACTIONS ({len(screens)}){NEWLINE}{NEWLINE}"
        f"{render_declared_screens(screens)}{NEWLINE}{NEWLINE}"
        f"{findings}{NEWLINE}{NEWLINE}"
        "TASK" + NEWLINE + NEWLINE + task
    )
    return FlowPrompt(
        system=TRANSCRIPT_NAVIGATION_SYSTEM_PROMPT,
        user=user,
        prompt_version=TRANSCRIPT_NAVIGATION_PROMPT_VERSION,
        segment_count=len(segment_ids),
        segment_ids=tuple(segment_ids),
    )


def build_transcript_evidence_retry_prompt(
    prompt: FlowPrompt, *, problems: Sequence[str], previous_json: str | None
) -> FlowPrompt:
    """Re-ask for a whole findings list, when there is no partial answer to keep.

    The extraction stage's equivalent of `build_repair_prompt`, used when the
    provider could not produce the schema at all — invalid JSON, a missing
    field — so no finding survived to be repaired in place. A citation defect
    takes the targeted path instead; see
    `build_transcript_evidence_repair_prompt`.

    It exists because the stage previously repaired through the *flow* prompt,
    which told the model to return "the corrected flow" and keep every "claim"
    while the schema it was decoding against was a findings list. The artifact's
    own vocabulary belongs in its own repair.
    """
    return _repair_prompt(
        prompt,
        problems=problems,
        previous_json=previous_json,
        artifact_label="findings list",
        instruction=(
            "Return the corrected findings list. Fix only what is listed above, "
            "keep every other finding, its standing and its citations exactly as "
            "they were, and keep reporting every finding these segments carry."
        ),
    )


def build_transcript_evidence_repair_prompt(
    prompt: FlowPrompt,
    *,
    defective: Sequence[Any],
    problems: Sequence[str],
) -> FlowPrompt:
    """Re-ask for **only** the findings a citation check rejected.

    The extraction stage used to repair through the flow repair prompt, which
    was wrong twice over. It resent the whole rejected batch and asked for all
    of it again — a second full-price generation, and in the failure this
    replaces, 14,340 output tokens against a 16,000 ceiling to fix three missing
    `inference_reason` strings, which truncated the run. And it spoke of a
    "corrected flow" and its "claims" when the stage returns a
    `TranscriptEvidenceBatch` of findings, so the model was reconciling an
    instruction for one artifact with a schema for another.

    This prompt names the defective findings and nothing else. The output is
    therefore proportional to the defect rather than to the chunk, and
    `app.flow.transcript.splice_repaired_evidence` puts the answers back so
    every finding that was already correct is preserved untouched.

    The segment catalogue is deliberately still present — `prompt.user` carries
    it — because a citation can only be corrected against the IDs it must be
    copied from.
    """
    if not defective:
        raise ValueError("an evidence repair prompt needs at least one defective finding")
    if not problems:
        raise ValueError("an evidence repair prompt needs at least one problem to fix")

    sections = [
        prompt.user,
        "",
        f"THESE {len(defective)} FINDINGS WERE REJECTED",
        "",
        render_transcript_evidence(defective),
        "",
        "WHY",
        "",
        *(f"- {problem}" for problem in problems),
        "",
        "RETURN ONLY THESE, CORRECTED",
        "",
        (
            "Return a findings list containing exactly these "
            f"{len(defective)} findings and nothing else. Keep each one's "
            "`evidence_id` **unchanged** — it is how the correction is matched "
            "to what it replaces. Keep its category, its standing and its "
            "statement as they are unless a problem above says otherwise, and "
            "fix only what is listed. Do not return the findings that were "
            "accepted, do not add new ones, and do not restate the rest of the "
            "conversation: everything else is already recorded and will be kept "
            "exactly as it is."
        ),
    ]
    return FlowPrompt(
        system=prompt.system,
        user=NEWLINE.join(sections),
        prompt_version=prompt.prompt_version,
        segment_count=prompt.segment_count,
        segment_ids=prompt.segment_ids,
    )


def build_transcript_flow_repair_prompt(
    prompt: FlowPrompt, *, problems: Sequence[str], previous_json: str | None
) -> FlowPrompt:
    """Re-ask the whole transcript flow after a validation failure."""
    return _repair_prompt(
        prompt,
        problems=problems,
        previous_json=previous_json,
        instruction=(
            "Return the corrected flow. Fix only what is listed above, keep "
            "every other claim and citation as it was, and keep representing "
            "every finding."
        ),
    )


def build_transcript_navigation_repair_prompt(
    prompt: FlowPrompt, *, problems: Sequence[str], previous_json: str | None
) -> FlowPrompt:
    """Re-ask for the navigation edges after a validation failure.

    Its own envelope, with the artifact named correctly: the stage returns
    navigation edges, not a flow and not a findings list. The catalogue of
    screens and declared actions is still in `prompt.user`, so a bad reference
    can be corrected against the IDs it must be copied from.
    """
    return _repair_prompt(
        prompt,
        problems=problems,
        previous_json=previous_json,
        artifact_label="navigation",
        instruction=(
            "Return the corrected navigation edges. Use only the screen IDs and "
            "action IDs listed above, exactly as written, and leave `action_id` "
            "null wherever no declared action on the from-screen causes the "
            "movement. Keep every edge that was already correct."
        ),
    )


def build_transcript_additions_prompt(
    prompt: FlowPrompt, *, missing: Sequence[Any], flow_json: str
) -> FlowPrompt:
    """Ask only for what the coverage audit found unrepresented.

    Deliberately not a regeneration. The flow in hand already represents most of
    the findings; re-asking for all of it to recover a few risks losing the rest,
    so this asks for the gap and the caller splices it in.
    """
    if not missing:
        raise ValueError("a transcript additions prompt needs at least one missing finding")

    sections = [
        prompt.user,
        "",
        "THE FLOW YOU RETURNED",
        "",
        flow_json,
        "",
        f"FINDINGS IT DOES NOT REPRESENT ({len(missing)})",
        "",
        render_transcript_evidence(missing),
        "",
        "ADD THEM",
        "",
        (
            "Return only what must be ADDED to represent the findings listed "
            "above. Put an addition to a screen the flow already has in "
            "`screen_patches`, naming its existing `screen_id` and only what is "
            "new; an action there may be triggered by one of that screen's own "
            "controls or by one the same patch adds, and never by a control on "
            "another screen. Put a screen the flow does not have in "
            "`new_screens`, as a whole screen. Put a rule spanning the flow in "
            "`rules`. Do not restate what the flow already contains, do not "
            "remove anything, and cite each finding's own segment IDs."
        ),
    ]
    return FlowPrompt(
        system=prompt.system,
        user=NEWLINE.join(sections),
        prompt_version=prompt.prompt_version,
        segment_count=prompt.segment_count,
        segment_ids=prompt.segment_ids,
    )


def build_continuation_prompt(
    prompt: FlowPrompt,
    *,
    collection: str,
    already_returned: Sequence[str] | Mapping[str, Sequence[str]],
    item_label: str,
    expected_total: int | None = None,
) -> FlowPrompt:
    """Ask for the *rest* of a collection the last answer ran out of room for.

    **Not a repair prompt**, and the difference is the whole point. A repair
    re-asks the same question because the answer was wrong; a continuation asks
    a *smaller* question because the answer was cut off. Telling a model its
    truncated answer was "rejected" and resending the whole request is how a
    fifteen-screen reconstruction pays for the first six screens twice and runs
    out of room at the same place again.

    So this keeps the repair envelope's proven parts — the same system prompt,
    the same version, the same catalogue resent in full, because the seam is
    single-shot and the model cannot pick correct segment IDs without it — and
    replaces the closing instruction with an exclusion list.

    **The exclusion list is identities, not content.** Resending the items
    already accepted would reintroduce the size problem the continuation exists
    to escape, and it would invite the model to revise them, which a
    continuation may not do: those items are already validated and recorded.
    Identities are short and are exactly what "do not repeat these" needs.

    `expected_total` is stated only when the caller genuinely knows it — the
    number of screens a capture observed, say. It is never guessed, because a
    made-up total is an instruction to invent items to reach it.
    """
    # `already_returned` may be a flat sequence (one collection) or a mapping of
    # collection name to identities (several), because a response that answers
    # with `qa` *and* `developer` has to exclude both — and a reader of the
    # prompt has to be able to tell which list an id came from.
    if isinstance(already_returned, Mapping):
        groups = [(name, list(ids)) for name, ids in already_returned.items() if ids]
        total = sum(len(ids) for _, ids in groups)
    else:
        groups = [(collection, list(already_returned))]
        total = len(groups[0][1])
    if not total:
        raise ValueError("a continuation prompt needs at least one returned item")

    listing: list[str] = []
    for name, ids in groups:
        if len(groups) > 1:
            listing.append(f"In `{name}`:")
        listing.extend(f"- {identity}" for identity in ids)
    sections = [
        prompt.user,
        "",
        "YOUR PREVIOUS ANSWER WAS CUT OFF",
        "",
        (
            f"The last response hit the output limit part-way through "
            f"`{collection}`. The {item_label}s listed below were received "
            f"complete and have been kept. Nothing is wrong with them."
        ),
        "",
        f"ALREADY RETURNED — DO NOT REPEAT ({total} {item_label}s)",
        "",
        *listing,
        "",
        "CONTINUE",
        "",
    ]
    instruction = (
        f"Return ONLY the {item_label}s that are still missing, as the same "
        f"structured output, with `{collection}` holding just those. Do not "
        f"repeat, restate, revise or re-number any {item_label} listed above — "
        f"they are already recorded, and repeating one does not add it twice, "
        f"it is discarded. Do not summarise what you returned before. Every "
        f"rule you were given above still applies to each new {item_label}: "
        "cite only segment IDs from the SOURCE SEGMENTS catalogue, copied "
        "verbatim, and give every claim at least one entry in `source_refs` "
        'with an `inference_reason` wherever confidence is "inferred". If '
        f"nothing is missing, return an empty `{collection}`. Return only the "
        "structured output, with no commentary."
    )
    if expected_total is not None:
        remaining = max(expected_total - total, 0)
        sections.append(
            f"{expected_total} {item_label}s are expected in total, so {remaining} remain."
        )
        sections.append("")
    sections.append(instruction)

    return FlowPrompt(
        system=prompt.system,
        user="\n".join(sections),
        prompt_version=prompt.prompt_version,
        segment_count=prompt.segment_count,
        segment_ids=prompt.segment_ids,
    )
