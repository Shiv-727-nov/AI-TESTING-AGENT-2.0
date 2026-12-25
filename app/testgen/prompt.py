"""Test-generation prompt construction (M5).

Pure text assembly. This module turns an **approved** `Flow` plus the project's
`SourceSegment`s into the system and user prompts that will be handed to
`app.llm.LLMProvider.generate_structured`. It imports no database, no
SQLAlchemy, no FastAPI and no vendor SDK, makes no network call, persists
nothing and **calls no provider** — every function here is a deterministic
function of its arguments, so the same inputs always produce byte-identical
prompts.

The *output* contract is `app.schemas.TestSuite`, and the provider constrains
generation to that JSON schema. The prompt therefore states only what the
schema cannot express: the traceability rules from `docs/ARCHITECTURE.md` ->
Traceability contract, and the cross-reference rule that a case's `screen_id`
must name a screen the approved flow declares.

**Why both the flow and the segments.** The flow says what the application
does; the segments are what a `source_ref` may point at. A suite generated
from the flow alone could not cite anything, because `source_refs` name
segments, not screens — so the catalogue is as mandatory here as it is for
reconstruction.

**Shared rule blocks, imported not copied.** `TRACEABILITY_RULES` and
`LANGUAGE_RULES` come from `app.flow.prompt`, which owns them, and the segment
renderers (`order_segments`, `render_segments`, `render_segment`) come from
there too. Nothing in `app.flow.prompt` is modified: it is pure text assembly
with no database or SDK import, so importing it keeps this module equally pure,
and importing rather than copying is what stops the traceability contract
drifting between the artifact that reconstructs a flow and the artifact that
tests it. `OBSERVED_SOURCE_RULES` is deliberately *not* imported — it tells a
reconstruction how to read a walkthrough capture, which is not this prompt's
job.

Budgeting is deliberately a hard limit: over the cap this module raises rather
than dropping segments, because silently truncating the evidence would produce
a suite whose `source_refs` no longer describe the whole input.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, ClassVar

from app.core.errors import AppError
from app.flow.prompt import (
    LANGUAGE_RULES,
    NEWLINE,
    TRACEABILITY_RULES,
    order_segments,
    render_segment,
    render_segments,
)

# Reused rather than redefined: `FlowPromptContext` is the application and
# testing scope a project's material belongs to, which is the same value
# whatever artifact is being generated from it. Aliased so this module's own
# signatures read in its own vocabulary, and re-exported so a caller never has
# to import from the flow package to build a test prompt.
from app.flow.prompt import FlowPromptContext as PromptContext
from app.schemas.enums import SourceConfidence
from app.schemas.flow import Flow
from app.schemas.source import SourceRef, SourceSegment
from app.testgen.environment import EnvironmentContract
from app.testgen.targets import addressable_controls, render_addressable_controls

#: Bumped whenever `SYSTEM_PROMPT` or the rendering format changes, so a stored
#: test suite can be traced to the prompt that produced it (via
#: `llm_calls.request_metadata`).
#:
#: 2 — added the OUTPUT DISCIPLINE section after the first live run truncated:
#: 15,985 output tokens of a 16,000 ceiling, `MAX_TOKENS`, no suite. Rules 1-12
#: unchanged apart from rule 11, which now names the coverage kinds that must
#: survive and points at the grouping rule.
#: 3 — stated the suite's maximum SIZE as numbers (rule 13), after a second
#: live run spent 31,983 of a 32,000 ceiling and still did not finish. Version
#: 2's instructions were all qualitative — "group", "keep short" — and a model
#: asked to cover 89 rules with no number to aim at wrote to fill whatever
#: ceiling it was given. The catalogue is also now the flow's own cited
#: segments rather than the whole project's, and the system prompt says the
#: approved flow is the specification and the segments are its evidence.
#:
#: 4 — put the DEVELOPER cases first and gave both kinds an explicit
#: minimum of one, after a live run returned 24 QA cases and no `developer`
#: key at all. The prompt had six maximums and no minimum, listed `qa` first
#: everywhere, and rule 17 literally said to write the QA cases *then* the
#: developer ones — so a model told to stop once coverage was represented
#: stopped after QA. The schema allowed it too; see
#: `app.testgen.schemas.GeneratedTestSuite`.
#:
#: 5 — made QA coverage **per screen**: every screen in the approved flow
#: owes at least `min_qa_per_screen` cases, so the suite minimum is derived
#: from the flow (11 screens -> 55 QA cases) rather than being one absolute
#: number. The previous 24/12/36 caps let a suite cover a few screens well
#: and leave the rest untested, which is not a test suite for the flow.
#: Rules 13 and 17 now carry the floor, and the task line names the screen
#: count and the arithmetic.
#:
#: 6 — added the EXECUTABLE CASES block (rules 19-23) after the first suite
#: that passed every M5 gate turned out not to be runnable: data that did not
#: match the action claiming it, "use a locked account" as a whole
#: precondition, expected results that asserted nothing, and an assertion
#: against an undefined `expectedDecimal`. The decidable half of the block is
#: enforced by `app.testgen.quality`; the rest is asked for here and reviewed
#: by a human, and rule 23 requires the uncertainty be marked rather than
#: dressed up as precision.
#:
#: 7 — added rules 24-26: self-consistency between a case's fixtures, steps
#: and assertions; reaching a later moment by moving a clock rather than
#: waiting; and the modality boundary. The last is the cross-modality audit's
#: one prompt finding — `OBSERVED_SOURCE_RULES` tells a *reconstruction* how to
#: read a recorded walkthrough, but nothing told the *generator* that a
#: recording cannot evidence a backend rule, so a suite built from a capture
#: could assert a status code or an API contract no segment states. Rules 24-25
#: are enforced deterministically by `app.testgen.quality`; rule 26 is not
#: decidable from the artifact (a validator cannot tell a backend claim from a
#: UI one) and is checked by a human, which is why it says to narrow or mark
#: rather than to omit.
#:
#: 8 — stated the per-QA-case **minimum** of one step (rules 9 and 15, the task
#: line and the repair instruction), after a live run returned six QA cases with
#: `"steps": []` — qa.20, qa.39, qa.40, qa.42, qa.44, qa.49 — and the whole
#: suite was rejected at the provider boundary. `app.schemas.testing.QATestCase`
#: has always declared `steps` with `min_length=1`, but that bound never reaches
#: the model: `app.llm.gemini` strips `minItems` deliberately, so the decoder
#: was free to emit an empty array. Version 7 stated the step *ceiling* three
#: times and the floor nowhere — the same asymmetry version 4 fixed for the
#: `developer` section, in the same place, for the same reason. Pydantic still
#: catches it on parse, so this changes what the model is asked for, not what is
#: accepted; a run at `testgen_max_provider_calls_per_run = 1` cannot afford the
#: repair that would otherwise correct it.
#:
#: 9 — taught rule 21 to write the **mechanism** and stopped rule 15 arguing
#: against it, after a live run on a prose source was rejected with 10
#: `unreproducible_precondition` problems and 1 `missing_test_data`. The
#: preconditions were bare states — "Zero stock", "Payment timeout",
#: "Pending payment", "failed refund" — which `app.testgen.quality` rejects
#: because nothing says how a test environment reaches them. Rule 21 had said
#: so since version 6 and was still ignored, and three things explain it:
#: rule 21 carried only the *failing* example where rules 19 and 20 each carry
#: a good/bad pair; rule 15's compact shape list told the model to list a
#: precondition only when the case cannot run without it, which reads as a
#: reason to keep them terse; and rule 20's example of a step needing no
#: `test_data` licensed a step that names the fields it fills to supply none.
#: So the rules now show what passing looks like, agree with each other, and
#: say what to do when the source establishes a state but not how to reach it.
#: Nothing in `app.testgen.quality` changed: the gate is unaltered and this is
#: an instruction change, which cannot guarantee compliance.
#:
#: 10 — stated the two legal shapes of `test_data`, after a live run returned
#: `""` at `qa.8.steps.0.test_data` and Pydantic rejected the suite with
#: `string_too_short`. `VerbatimStr` carries `min_length=1`, and like every
#: other length bound it never reaches the model: `app.llm.gemini` keeps no
#: `minLength`, so the decoder is offered a bare `string | null` and an empty
#: string is a legal answer to it. Version 9's own wording invited one — it
#: said a field left blank or unchecked still 'carries those values', which
#: reads as a licence to carry "". Rule 20 now says null or a non-empty
#: string, never `""`, and that a deliberately blank field is *described* in
#: the string beside the values it does supply. The same shape as version 8:
#: a constraint the schema enforces and the wire cannot carry has to be
#: asked for in words.
#:
#: 11 — said *where* the setup mechanism goes. Rule 21 had required one
#: since version 6 and version 9 showed what one looks like, but neither
#: said which field it belongs in, and `app.testgen.quality` reads only
#: `preconditions` and a step's `test_data` — a mechanism written into the
#: title or the action does not count. The other half of the same run was
#: a validator false positive, fixed there rather than here:
#: `_OBSERVATION_ACTION` stops an inspection step being read as data entry
#: because it mentions an input, a type or an upload as a noun.
#:
#: Version 12 adds rule 27, which says where an outcome's *words* come from.
#: Rule 22 already demanded an observable outcome and the exact message
#: "whenever the source establishes it", and a real suite still came back with
#: "the description states the storage cannot be expanded" while the segment it
#: cited said `internal storage cannot be expanded` — unverifiable prose beside
#: the text it paraphrased. Two cases of fifteen lost a checkable outcome that
#: way, and seven more claimed a destination or a state without naming the
#: screen the flow lists or the element it labels. Rule 27 states all three
#: groundings, and `app.testgen.quality.lost_exact_text` detects the first of
#: them from the artifact plus the segments a case cites, so the gap is caught
#: and not merely forbidden. The rule costs 963 characters, which is why the
#: size guard moved with it.
#:
#: Version 16 closes two grounding gaps, both measured rather than guessed.
#: Rule 11 named six kinds of case and the schema's `category` enum carries
#: nineteen, so twelve - boundary/`edge` among them - were reachable only by a
#: model that read the enum and guessed when to use them. It now states the
#: vocabulary and, more importantly, the *applicability* test: write the
#: categories THIS flow supports, and do not force one it gives no basis for.
#: It also states the rule `app.testgen.analysis.behaviour_coverage` now
#: checks - every declared constraint earns a case that tries to violate it -
#: because a gate should ask for what it measures. An all-positive suite
#: against a flow declaring two validations and a lockout rule previously
#: passed every gate with no finding at all.
#:
#: `render_approved_flow` also now carries each part's **evidence and
#: confidence**. The flow's refs have always held `confidence` and
#: `inference_reason`; none of it reached the prompt, so the model saw a flat
#: catalogue with no segment IDs and had to re-derive which segment each screen,
#: validation and rule rested on from the raw segment text it was given
#: separately. It can now cite what the flow itself cites, and can tell an
#: explicitly stated constraint from an inferred one - which is what rule 12's
#: "where the source is silent" depends on being able to see.
#:
#: Version 17 reverses one sentence of rule 28, and the reason is the clearest
#: case yet of a prompt and a gate disagreeing. It said "**Leave the list empty
#: rather than inventing a check**", which is sound anti-fabrication advice and
#: was followed exactly: a real generation returned fifteen QA cases with
#: `assertions: []` on every one - fifteen outcomes with nothing checking them.
#: `app.testgen.quality` now requires an assertion on any case that is not
#: `exploratory`, so the old sentence would have told the model to produce what
#: the gate rejects, and bought a repair round every run.
#:
#: The anti-fabrication intent is kept, because it was right: an invented check
#: is still worse than none. What changes is where an unverifiable outcome
#: goes - `category: exploratory`, which is what that category is for, rather
#: than a silently empty list that reads as an oversight. +79 characters, by
#: replacing the sentence rather than adding to it.
#:
#: Version 18 follows three contract changes, and exists because two of the
#: rules had become instructions to fabricate. Rule 10 told the model to name
#: `component`, `function_under_test` and `framework` - all three were
#: *required* by `UnitTestCase`, and nothing this project ingests is source
#: code, so the rule obliged every developer case to invent symbols nobody
#: could confirm. One real run produced `PricingEngine.calculateDisplayedPrice`
#: on a `jest` framework from a web walkthrough. The three fields are now
#: optional and `grounding` says which kind of case it is, so rule 10 says to
#: name them only after inspecting code and to omit them otherwise.
#:
#: Rule 29 gained `behavior_support`, which is the first time a case can say
#: whether its expected result is stated, derived, exploratory or an open
#: question. It was previously inferable only by reading every cited segment,
#: so a confident-looking outcome and a guess were indistinguishable.
#:
#: +801 characters, the ceiling 18,900 -> 19,800. Both additions replace
#: instructions that were actively wrong rather than adding advice, which is
#: why neither was trimmed to fit: a prompt that asks for an invention costs
#: more than its own length.
#:
#: Version 19 marks three fields required in rule 29, after the v18 run showed
#: what a warning-only field is worth: fifteen cases with `application_area`
#: and `test_level` null on every one, and `risk` null on all six marked
#: critical or high - the same three the prompt had asked for since v6. They
#: are now blocking at the generation gate, so the instruction says so, and
#: `risk` names the way out that is honest rather than inventive: a case that
#: cannot ground its urgency marks itself `medium` or `low`.
#:
#: No ceiling move. The additions were trimmed to fit the 19,800 v18 set,
#: because clarifying three fields the rule already described is not the same
#: kind of change as adding a rule.
#:
#: Version 20 requires `objective`, which the v19 run left null on all
#: fifteen cases while filling `application_area` and `test_level` - the two
#: that had just become blocking. The pattern has now repeated three times: a
#: field the prompt describes and nothing enforces is a field left empty. The
#: bullet said "when the title does not", which read as an excuse to omit it
#: always; it is now required, and repeating the title does not count.
#:
#: No ceiling move - the sentence was replaced, not added to.
#:
#: Version 21 touches only the **repair** instruction, which is why
#: `SYSTEM_PROMPT` is byte-identical to v20's and no size guard moved. A run
#: that cleared traceability was refused by the quality gate with
#: `missing_assertions` and `thin_objective` on every case and `thin_risk` on
#: the five marked critical or high - and the repair instruction's list of
#: standing invariants named none of those fields. The per-case problems were
#: there, so the model knew *which* cases were wrong; what it was not told is
#: that these fields are required of every case, which is what the invariant
#: list is for. It now names them, and names the honest way out of `risk`:
#: lower the priority rather than invent a rationale.
#:
#: The root cause was the generation schema - `objective` and `assertions` were
#: optional, so a constrained decoder could omit them, exactly as `source_refs`
#: could before v20's sibling fix. That is corrected in
#: `app.testgen.schemas.GeneratedQATestCase`, not here.
#:
#: Independent of `app.flow.prompt.PROMPT_VERSION`: the two prompts have
#: separate text and change for separate reasons. The shared rule blocks are
#: imported from there, so a change to *those* moves both versions — which is
#: exactly why a test pins this prompt's blocks against their source.
#: 22 — answered the question rule 21 had been asking since version 6. The rule
#: demanded the fixture, seed or simulation that produces a state, and the same
#: sentence forbade claiming one the source does not support — with nothing
#: telling the model what this project's source *does* support. A CampusOne
#: suite was rejected on 2026-10-24 over ten cases of exactly that shape (four
#: bare state preconditions, six steps with no `test_data`) while its own
#: specification stated pre-seeded fictional users, seeded test accounts,
#: identifier conventions such as STU-20481, and the five-failure lockout rule
#: BR-03.
#:
#: `ENVIRONMENT_HEADING` now carries those statements, quoted with their segment
#: ids and grouped by what each licenses, plus an explicit list of what is
#: **not** established — credentials above all, which no CampusOne segment
#: gives. Rule 21 points at it.
#:
#: The version moves because rule 21's own text moves, and rule 21 is in the
#: system prompt on every call. That is the difference from
#: `DIRECTIVES_HEADING`, which deliberately kept version 21: a run with no
#: directives renders byte-identical bytes and is genuinely not asking for
#: anything different, whereas every run now carries the new sentence.
#: `environment_segment_ids` records which segments the section quoted, so a run
#: that had no contract to send stays distinguishable from one that did at the
#: same version.
PROMPT_VERSION = 24

#: Largest number of segments allowed in one generation. The caller may
#: override it; `app.testgen.service` wires this to `Settings.testgen_max_segments`
#: the way `app.flow.prompt.DEFAULT_MAX_SEGMENTS` is wired to
#: `Settings.flow_max_segments`.
DEFAULT_MAX_SEGMENTS = 400


@dataclass(frozen=True)
class SuiteLimits:
    """How much QA coverage every screen owes, and how big the suite may get.

    **QA coverage is per screen, not a suite total.** The approved flow is the
    specification, so every screen in it is owed tests; a suite that spends 24
    cases on three screens and none on the other eight has not tested the
    flow, however good those 24 are. `min_qa_per_screen` is therefore the
    binding requirement and the suite minimum is derived from the flow
    (`required_qa`), which makes it scale with the artifact instead of needing
    a new number each time a screen is added.

    Developer cases are a separate category with its own floor. They are not
    per-screen: a unit case targets a function, and functions do not map onto
    screens one for one.

    Everything here is enforced deterministically by `app.testgen.service`,
    and the maximums exist because three live runs truncated. Nothing is ever
    truncated after the fact — an over-cap suite is rejected, an under-covered
    one is reported screen by screen.
    """

    #: The requirement: every screen in the approved flow owes at least this
    #: many QA cases. 11 screens therefore means at least 55.
    min_qa_per_screen: int = 5
    #: Headroom above it, so a screen with more meaningful behaviour can carry
    #: more without the suite becoming unbounded. Binds **per screen** as well
    #: as in aggregate: see `overfull_screens` and `exceeded_by`.
    max_qa_per_screen: int = 8
    #: At least one developer case, always. Stated as its own floor because
    #: "both kinds are mandatory" is a separate rule from QA coverage.
    min_developer: int = 1
    max_developer: int = 12
    #: Absolute backstop across both kinds, independent of the screen count. A
    #: flow large enough to need more than this is a configuration decision,
    #: not something to discover at the output ceiling.
    max_total: int = 100
    #: Most `steps` one QA case may list. A case needing more is really several
    #: cases, or one with an over-long setup narrated as steps.
    max_qa_steps: int = 6
    #: Most `assertions` one developer case may list.
    max_developer_assertions: int = 5

    def __post_init__(self) -> None:
        values = (
            self.min_qa_per_screen,
            self.max_qa_per_screen,
            self.min_developer,
            self.max_developer,
            self.max_total,
            self.max_qa_steps,
            self.max_developer_assertions,
        )
        if min(values) < 1:
            raise ValueError(f"every suite limit must be >= 1, got {self}")
        if self.max_qa_per_screen < self.min_qa_per_screen:
            raise ValueError(
                f"max_qa_per_screen {self.max_qa_per_screen} is below "
                f"min_qa_per_screen {self.min_qa_per_screen}"
            )
        if self.max_developer < self.min_developer:
            raise ValueError(
                f"max_developer {self.max_developer} is below min_developer {self.min_developer}"
            )

    def required_qa(self, screen_count: int) -> int:
        """Fewest QA cases a suite for this many screens can have."""
        return screen_count * self.min_qa_per_screen

    def allowed_qa(self, screen_count: int) -> int:
        """Most QA cases a suite for this many screens may have."""
        return screen_count * self.max_qa_per_screen

    def required_total(self, screen_count: int) -> int:
        """Fewest cases of both kinds together."""
        return self.required_qa(screen_count) + self.min_developer

    def satisfiable_for(self, screen_count: int) -> bool:
        """Whether `max_total` can hold the coverage this flow requires.

        False is a configuration error, not a model failure: no suite could
        satisfy both, so the request must not be sent at all.
        """
        return self.required_total(screen_count) <= self.max_total

    def max_screens(self) -> int:
        """The largest flow these limits can be satisfied for, in screens.

        The arithmetic the refusal used to leave the reader to do. At 5 cases per
        screen, 1 developer case and a 100-case backstop this is 19 - and 19 is
        the number someone partitioning a 150-screen flow actually needs, so it
        is computed here rather than rediscovered each time.

        Zero when even one screen cannot fit, which is a configuration so narrow
        that no request could ever succeed.
        """
        if self.min_qa_per_screen < 1:
            return self.max_total
        return max((self.max_total - self.min_developer) // self.min_qa_per_screen, 0)

    def fits_output_ceiling(
        self, screen_count: int, *, max_output_tokens: int, tokens_per_case: int
    ) -> bool:
        """Whether the suite this many screens requires can fit in one response.

        The second half of a check that was only ever half done. `max_total`
        bounds the case *count*, and nothing related that count to the number of
        tokens the response may use - so a configuration could demand 100 cases
        inside a 16,000-token ceiling, which at an observed 200-350 tokens per
        case cannot be written, and the only way to find out was to pay for the
        truncation.

        Judged on the *required* count rather than the maximum: the floor is what
        the suite must contain to be accepted, so it is the figure that has to
        fit. A model that then writes more is bounded by `max_total` as before.
        """
        if tokens_per_case < 1:  # pragma: no cover - configuration is validated
            return True
        return self.required_total(screen_count) * tokens_per_case <= max_output_tokens

    def max_screens_for_output(self, *, max_output_tokens: int, tokens_per_case: int) -> int:
        """The largest flow whose required suite fits in one response."""
        if tokens_per_case < 1 or self.min_qa_per_screen < 1:  # pragma: no cover
            return self.max_screens()
        affordable_cases = max_output_tokens // tokens_per_case
        return max((affordable_cases - self.min_developer) // self.min_qa_per_screen, 0)

    def exceeded_by(self, *, qa: int, developer: int, screen_count: int) -> list[str]:
        """Prompt-ready lines for each maximum the suite breaks."""
        problems: list[str] = []
        allowed_qa = self.allowed_qa(screen_count)
        if qa > allowed_qa:
            problems.append(
                f"the suite has {qa} QA cases; the maximum is {allowed_qa} "
                f"({self.max_qa_per_screen} per screen across {screen_count} "
                "screens). Combine related checks rather than deleting coverage."
            )
        if developer > self.max_developer:
            problems.append(
                f"the suite has {developer} developer cases; the maximum is "
                f"{self.max_developer}. Group assertions against the same "
                "function into one case rather than deleting coverage."
            )
        if qa + developer > self.max_total:
            problems.append(
                f"the suite has {qa + developer} cases in total; the maximum is "
                f"{self.max_total}. Combine related checks rather than deleting "
                "coverage."
            )
        return problems

    def short_screens(self, qa_by_screen: Mapping[str, int]) -> list[str]:
        """Prompt-ready lines for every screen owed more QA cases.

        `qa_by_screen` must already carry an entry for every screen the
        approved flow declares, including the ones with no cases at all — a
        screen missing from the suite is the failure this exists to catch, so
        it cannot be allowed to be missing from the count either.
        """
        return [
            (
                f"screen {screen_id!r} has {count} QA case(s); every screen needs "
                f"at least {self.min_qa_per_screen}. Add cases drawn from what the "
                "approved flow and its cited segments establish for that screen — "
                "do not invent behaviour, and do not duplicate a case to reach the "
                "count."
            )
            for screen_id, count in sorted(qa_by_screen.items())
            if count < self.min_qa_per_screen
        ]

    def overfull_screens(self, qa_by_screen: Mapping[str, int]) -> list[str]:
        """Prompt-ready lines for every screen carrying too many QA cases.

        The counterpart of `short_screens`, and the per-screen half of
        `max_qa_per_screen`. `exceeded_by` checks the same ceiling in aggregate
        (`max_qa_per_screen` x the screen count), which bounds the suite but
        says nothing about its distribution: 11 cases on one screen and 5 on
        another is 16, inside the aggregate allowance for two screens, while
        one of those screens is well past the ceiling the prompt states. The
        aggregate check cannot see that, so this one exists.

        `qa_by_screen` is counted from the **suite**, not from the flow: a
        screen with no cases cannot be over its maximum, so — unlike
        `short_screens` — there is nothing an absent entry could hide.
        """
        return [
            (
                f"screen {screen_id!r} has {count} QA case(s); at most "
                f"{self.max_qa_per_screen} are allowed for one screen. Combine "
                "related checks on that screen into single cases rather than "
                "deleting coverage, and do not move cases onto another screen to "
                "fit — a case counts for the screen it starts on."
            )
            for screen_id, count in sorted(qa_by_screen.items())
            if count > self.max_qa_per_screen
        ]


#: Sized from the coverage requirement, measured rather than guessed. One
#: compact QA case costs ~112 output tokens and one developer case ~104, so
#: the real approved flow's 11 screens need ~6,300 tokens at the 5-per-screen
#: minimum and ~11,100 at the 8-per-screen maximum with 12 developer cases.
#: `Settings.testgen_max_output_tokens` is sized from that worst case.
#:
#: `app.testgen.service` wires these to settings, so an operator can retune
#: them per project without touching this module.
DEFAULT_SUITE_LIMITS = SuiteLimits()

#: `render_segment` is re-exported for the same reason `app.flow.prompt`
#: exposes it: a caller that needs to show one catalogue entry — a repair
#: detail, a debug capture — must format it the way the prompt did.
__all__ = [
    "DEFAULT_MAX_SEGMENTS",
    "DEFAULT_SUITE_LIMITS",
    "OUTPUT_DISCIPLINE_RULES",
    "PROMPT_VERSION",
    "SYSTEM_PROMPT",
    "TEST_QUALITY_RULES",
    "TEST_SUITE_RULES",
    "PromptContext",
    "SuiteLimits",
    "TestGenPrompt",
    "build_test_suite_prompt",
    "build_test_suite_repair_prompt",
    "output_discipline_rules",
    "render_approved_flow",
    "render_segment",
    "system_prompt",
]

#: The rules that are about *tests*, as opposed to traceability or language.
#: Numbered from 6 because `TRACEABILITY_RULES` owns 1-5, the same convention
#: `app.flow.prompt.SYSTEM_PROMPT` follows.
TEST_SUITE_RULES = """\
TEST RULES

6. Write both kinds of case, **developer first**. `developer` holds unit \
cases a developer implements against one function; `qa` holds \
manual/functional cases a tester runs against the live application. \
Developer cases are not optional and are not a summary of the QA ones: they \
target backend and business-rule behaviour — a calculation, a state \
transition, a validator, an authorization decision — and assert its outcome \
directly, rather than driving a screen. A check that can be made against a \
function belongs in `developer`, not duplicated in `qa`.
7. Every `test_id` is unique across the WHOLE suite — `qa` and `developer` \
together, not per field. Use a readable prefix per kind, e.g. QA-001, UT-001.
8. Every QA case's `screen_id`, and every developer case's `screen_id` when you \
set one, must name a screen listed in the APPROVED FLOW below, copied verbatim. \
Never invent one, and never cite one that is not listed. A developer case \
belonging to no particular screen leaves `screen_id` null.
9. A QA case's `steps` are in execution order, one action per step, and \
`test_data` carries the input that step uses when it needs one. \
`expected_result` states the one observable outcome the case asserts. **Every \
QA case has at least one step.** `"steps": []` is forbidden and the key is \
never omitted: a case a tester cannot execute is not a test case, and one \
empty `steps` array rejects the WHOLE suite.
10. A developer case lists an assertion. Name `component`, \
`function_under_test` and `framework` **only if implementation code was \
inspected**, and say so with `grounding: inspected`. You have not seen any: \
the sources here are documents, transcripts and captures, never code. So omit \
all three and leave `grounding: discovery_required`, which makes the case a \
discovery requirement - honest, and useful. A plausible-looking function name \
is an invention, and rule 12 forbids it.
11. Cover what the flow and the segments actually establish, and keep that \
coverage meaningful. **Decide which categories apply to THIS flow, then write \
those.** `category` may be: functional, positive, negative, validation, edge \
(boundary values), business_rule, state_transition, integration, ui, api, \
security, accessibility, compatibility, performance, reliability, regression, \
data_integrity, concurrency, exploratory. Each must be earned by something \
stated: a declared validation earns a validation or edge case, a rule earns a \
business_rule or negative case, a declared transition earns a state-transition \
case, a stated role or permission earns a security/authorization case. \
`test_type` lists any further category a case also satisfies. **Every declared validation and rule \
earns a case that tries to violate it**, asserting the refusal and citing that \
part's own segment — confirming the happy path does not test a constraint. \
**Force no category the flow gives no basis for**: with no stated budget, \
concurrent actor, device matrix or accessibility requirement, a performance, \
concurrency, compatibility or accessibility case would be invented, and rule \
12 forbids that. Omitting an unsupported category is correct, not a gap. \
Coverage of the supported kinds is never what you drop to save room — rule 14 \
says what to do instead. `category` and `priority` describe the case you \
wrote, so do not mark a routine path critical.
12. Do not invent behaviour to make coverage look complete. Where the source \
is silent, write no case. A small suite for a small flow is the correct \
answer; rule 5 applies here as it does to the flow.\
"""


#: Rules 13-17. Separate from the rules *about tests* because these are about
#: the response itself, and they exist for a measured reason: the first live run
#: against an 11-screen flow carrying 89 rules spent 15,985 of a 16,000 output
#: ceiling and stopped at `MAX_TOKENS` mid-suite. Nothing above bounded the
#: response, so "cover what the flow establishes" read as one case per
#: proposition plus negatives — over 150 cases — and a truncated response is
#: not a partial suite, it is no suite at all.
#:
#: The bound is therefore stated twice, independently: here, so the model aims
#: for a complete compact document, and in `Settings.testgen_max_output_tokens`,
#: so a model that ignores this still cannot run past a ceiling. Neither is a
#: cap on *coverage* — rule 14 spends the saving on grouping, not on dropping
#: cases.
@lru_cache(maxsize=16)
def output_discipline_rules(limits: SuiteLimits, screen_count: int) -> str:
    """Rules 13-18: how big the response may be, and how to spend that room.

    Parameterized over `limits` because the single most effective instruction
    turned out to be a **number**. Two live runs failed without one: the first
    spent 15,985 of a 16,000 ceiling, and the second — after the fields had
    been told to be compact and related checks to be grouped — spent 31,983 of
    32,000. The model wrote to fill whatever bucket it was given, because
    "cover what the flow establishes" over 89 rules has no natural stopping
    point. Rule 13 now gives it one.

    The caps are enforced as well as stated: `app.testgen.service` rejects an
    over-cap suite and repairs it once. Neither the prompt nor the service ever
    deletes cases on the model's behalf.
    """
    required_qa = limits.required_qa(screen_count)
    allowed_qa = limits.allowed_qa(screen_count)
    return f"""\
OUTPUT DISCIPLINE

Your whole response is one JSON document matching the schema. It has a size \
limit, and a response cut off mid-document is discarded entirely, not kept as \
a partial suite. Write a complete, compact suite, not a sprawling one that \
does not finish.

13. **Every screen in the APPROVED FLOW needs at least {limits.min_qa_per_screen} QA cases.** This flow has {screen_count} screens, so the suite needs **at least {required_qa} QA cases** — and at least {limits.min_developer} developer case. Those are floors, not targets to stop at; the ceilings are {limits.max_qa_per_screen} QA cases per screen ({allowed_qa} across this flow), {limits.max_developer} developer cases, and {limits.max_total} cases in total. A suite outside any of these is rejected, so plan the whole flow first: decide each screen's most important behaviour and spend its cases on it.
14. **Group, do not duplicate.** Checks that share one setup and one screen \
belong in ONE case: a field's length, format and required-ness are one \
validation case, not three; a developer case may carry several `assertions` \
against the same function. Where two cases would differ only in a value, write \
ONE and put the values in `test_data` — two cases that differ only by data are \
a duplicate, not coverage. Grouping is how the suite fits rule 13 without \
losing what rule 11 asks for: grouping costs no coverage, and dropping a \
boundary or security case does.
15. Keep every field short, and keep every case within these shapes:

   * a QA case has **at least 1 and at most {limits.max_qa_steps} `steps`**, one action each, in execution order — never an empty `steps` array. A case needing more is really several cases, or one narrating its setup as steps — put the setup in `preconditions`. Set `test_data` only where the input matters.
   * a developer case has **at most {limits.max_developer_assertions} `assertions`** and a `setup` of a line or two. List `mocks_needed` only for collaborators it must replace.
   * a `title` is one clause naming what is tested, not a sentence explaining it. `expected_result` is one observable outcome. List a precondition only when the case genuinely cannot run without it — never one the `screen_id` already implies, and always one for a record in a non-default state, which rule 21 says how to write.
   * prefer **one or two `source_refs`** per case where that supports it. Cite more only where it rests on more.
16. Write no prose outside the JSON. No commentary, no preamble, no markdown, \
no code fences, no explanation of your choices, no summary of what you \
produced, no notes about coverage or anything you left out. If something needs \
saying, it belongs in a field the schema already has, or nowhere.
17. **Cover every screen, and both sections, before you finish.** Work through the screens in the order the APPROVED FLOW lists them; do NOT spend the output on the first few screens and leave the rest with none — that is rejected, and so is one with an empty `developer` section however good its QA cases are. Write the developer cases first, then the QA cases screen by screen, and do not stop until every screen has its {limits.min_qa_per_screen} and both sections exist. If you are running long, make the remaining cases shorter — never skip a screen, and never pad a screen with near-duplicates that differ only by data just to reach the count.
18. STOP as soon as the JSON document is closed. Emit nothing after it.\
"""


#: The screen count the module-level constants render for: the real approved
#: English flow. The rules are per-screen, so a constant has to pick a flow
#: size to read as prose; a test pins the arithmetic for this one.
REFERENCE_SCREEN_COUNT = 11

#: The block as the default limits render it. Kept as a module constant because
#: `SYSTEM_PROMPT` is one too, and a test pins both.
OUTPUT_DISCIPLINE_RULES = output_discipline_rules(DEFAULT_SUITE_LIMITS, REFERENCE_SCREEN_COUNT)

#: Rules 19-23: whether the cases can actually be **run** (M5.2).
#:
#: Numbered after the output-discipline block so the prompt reads in order.
#: Separate from `TEST_SUITE_RULES` because those say *what to cover* and these
#: say *how complete each case must be* — and because they exist for their own
#: measured reason: the first suite that passed every M5 gate, 55 QA and 6
#: developer cases, still could not be executed. A step claimed to enter an
#: email "with spaces and uppercase" and supplied `Test@Example.com`. A lockout
#: case's entire precondition was "use a locked account". An `expected_result`
#: read "Information is shown as per marketplace support". An assertion
#: compared against `expectedDecimal`, which the case never defined.
#:
#: `app.testgen.quality` enforces the decidable half of this block
#: deterministically. The rest — whether 999.99 is the boundary the source
#: establishes, whether a cart-merge case asserts the quantity it should — is
#: asked for here and checked by a human, because a validator that guesses at
#: meaning rejects correct work. Rule 23 is what keeps that honest.
TEST_QUALITY_RULES = """\
EXECUTABLE CASES

19. **The data must exercise the case.** Whatever a step's action or the \
case's title claims about an input, `test_data` must actually be that value, \
character for character. "Enter an email with surrounding spaces and \
uppercase" takes `  Test@Example.com  `, never `Test@Example.com`. A boundary \
case takes the boundary the source states — `999.99` and `1000.00`, not "a \
large amount". Coupons, addresses and stock levels are concrete values, not \
descriptions.
20. **A step that consumes an input must have one, somewhere.** Put it in \
`test_data`, or state it in `preconditions`, or write it into the action \
itself — one of the three, and never two that disagree. **`test_data` is \
either null or a non-empty string; `""` is never valid.** Use null when the \
step supplies no input of its own: clicking Submit after earlier steps \
supplied the values takes none, and inventing some would be noise. A step \
that names the fields it fills carries their values, and a field left \
blank, unchecked or at its default is *described* in that same non-empty \
string \
— "email user@example.com, Accept Terms left unchecked" \
— never written as an empty string. A \
synthetic fixture value is fine where the source states the rule but not the \
data; say it is a fixture, and invent no rule to go with it.
21. **State must be reproducible.** A case needing a locked account — or any \
record in a non-default state: unverified, expired, discontinued, out of \
stock, held, duplicated, pending, timed out, refunded, restricted, \
failing, or owned by someone else — must say **in `preconditions`, how \
that state is produced**: the fixture, seed, factory, admin step, \
configuration, stub or simulation a tester or CI job uses. **Write the \
mechanism, not the state.** Not "Zero stock" but "seed the product with \
stock 0 through the inventory fixture"; not "Payment timeout" but \
"configure the payment stub to time out". A bare state names what you want \
and not how to get it: nobody can run the case, and the suite is rejected. \
Where the source establishes the state but nothing establishes how to reach \
it, say so in the precondition and cite the segment with confidence \
"inferred" rather than inventing a mechanism. Name no real production \
record, and claim no fixture, API or admin screen that the source does not \
support. **A TEST ENVIRONMENT section, where given, is the closed list of what \
the source does support**: take the mechanism and the values from it and cite \
its segment; treat anything absent as unknown and say so, rather than \
inventing a fixture, credential or route.
22. **Assert something observable.** `expected_result` names the value, \
message, state change, status or invariant the case checks — the exact error \
text, redirect or total — whenever the source establishes it. "The system \
handles this correctly", "the operation succeeds" and "as per marketplace \
support" assert nothing and are rejected. A developer case's `assertions` are the same rule in code: every \
value an assertion compares against is defined in `setup` or is a literal in \
the assertion — never a bare `expectedDecimal` the case never sets — and where \
the scenario fixes an exact quantity, assert it as well as any invariant like \
`quantity <= stock`. Define in `mocks_needed` whatever external behaviour the \
case replaces, and leave `file_path_hint` null unless the source names a file.
23. **Precision is never invented.** If the source does not establish the \
exact message, boundary or rule, do not write one to look precise. Assert what \
the source does establish, and cite the segment with confidence "inferred" and \
an `inference_reason` saying what you concluded and why. An uncertain case \
marked uncertain is useful; a confident guess is worse than no case. Rule 12 \
applies: invent no behaviour to fill a quota.
24. **A case agrees with itself.** Every fixture a step, a value or an \
`expected_result` names is the one `preconditions` seeds, spelled the same \
throughout; acting on `RECORD-A` while the setup seeds `RECORD-B` is a case \
nobody can run. Same between `assertions` and `setup`. An exact count needs \
that number in the setup.
25. **Move the clock; never wait.** Reach an expiry, timeout or lock window by \
advancing a test clock, reading the interval from config, or simulating it — \
"wait fifteen minutes" is not a step. Replace external dependencies with test \
doubles and seed state directly: each case starts clean, passing alone.
26. **Evidence has a modality.** A recording shows screens, controls, \
interactions and navigation; it cannot show a backend rule. Never turn a \
working UI path into a status code, API contract or stored-state claim no \
segment states — narrow the assertion, or mark it `inferred`.
27. **Ground the outcome's words in the evidence.** Rule 22 asks for an \
observable outcome; this says where its words come from.
   * **Text** the outcome turns on, and a segment you cite carries: quote it \
verbatim. A paraphrase of screen text is unverifiable, and wording no segment \
carries is invented.
   * **A destination**: name the screen exactly as the APPROVED FLOW lists it, \
or a URL a segment records. Rule 8's spelling rule applies to outcomes too — \
"remains on the cart view" is not checkable, "remains on `cart.html`" is.
   * **An element's state**: name the element as the flow labels it, and claim \
only what the state shows. A visible player is not proof it played; an open \
dialog is not proof of what it did. Make the stronger claim separately.
   * Evidence for none of these: say what the case checks, and cite the \
segment `inferred` with an `inference_reason`. An honestly unverifiable \
outcome is a usable case; a confident paraphrase is not.\
28. **Three structured fields, filled only from evidence.**
   * `target` on a step: the control it acts on. **Where an ADDRESSABLE \
CONTROLS section is given, copy the name from it verbatim** - it is the \
closed set of controls the evidence recorded, and a target outside it \
resolves to nothing. With no such section, name the control as the APPROVED \
FLOW labels it, or describe the one the scenario establishes - "the Name \
field in the order dialog". **Never a CSS selector, an XPath or an invented \
identifier**: `search-input` and `shorts_nav` are inventions, not names. \
Null for a step that acts on nothing in particular.
   * `assertions`: the checkable parts of `expected_result`, one object \
each, with `verification_method` saying how it is checked - UI text, URL, \
element state, API response, stored data, or manual. **An `element state` \
assertion names the state**: checked, unchecked, enabled, disabled, focused, \
its value, or visible. "The checkbox is correct" names none, and a state the \
sentence does not name is one nothing can check. Two claims in one \
outcome are two assertions. **Every case needs at least one, and a case \
with none is rejected.** Never invent a check to fill it: if the evidence \
cannot establish the outcome, the case is `exploratory` and says so in \
`category` - that, not an empty list, is how an open question is written.
   * `status`: omit it. It records whether the case has been *run*, every \
new case is NOT_RUN, and a suite claiming otherwise is rejected.\
29. **The rest of a case's fields: from the evidence, or not at all.** \
Each is optional, and an empty list or a null is the right answer when the \
source does not support one. A field filled to look complete is worse \
than an empty one, because a reader cannot tell it from a finding.
   * `objective` is **required on every case** and says what behaviour or \
risk it verifies; repeating the title is not an objective. \
`application_area` is the functionality under test - \
"checkout totals" - which is not the screen it starts on. \
`requirement_reference` is a requirement the source actually names, or \
the exploratory objective; never an identifier you mint.
   * `behavior_support` is **required on every case** and says what kind of \
claim `expected_result` is: `explicit` when a segment states that outcome - \
and at least one you cite must be `explicit` - `derived` when it follows from \
something stated, `exploratory` when the case exists to find out, and \
`clarification_required` when a human must answer before any outcome can be \
written. Guessing `explicit` for a derived outcome is the fabrication this \
field exists to stop.
   * `test_type` lists **every** category that applies, the primary one \
first and matching `category`. `test_level` is what the case exercises - \
UI, API, integration, system, performance, security - which is a \
different question from which section it is in. **Both are required on every \
case**, and both follow from the case and the flow.
   * `risk` needs all three of impact, likelihood and a rationale that \
cites what the source says, and is **required on any case marked `critical` \
or `high`**. Cannot ground it? Mark the case `medium` or `low` instead.
   * `test_data` describes the case's data as a whole; a step's own \
`test_data` is what that step types, and neither replaces the other. \
Name secrets in `secret_references` and keep their values out.
   * `expected_results` lists every observable outcome, the one in \
`expected_result` first.
   * `automation`: `automatable` is true, false, or **null** when you \
cannot tell - which is usually the answer, since you have not looked for \
a locator. Say what stands in the way in `automation_notes`: a locator \
to discover, a check no tool here can make, or a judgement for a human.
   * `evidence_required`, `cleanup`, `tags` and `notes` stay empty unless \
the source gives them. Leave `actual_result` and `failure_classification` \
null: nothing has run this case.\
30. **Three things the schema cannot tell you.** `test_type` draws on \
the whole category vocabulary, not only the functional ones: name \
security, accessibility, performance, concurrency, integration or any \
other category the source actually supports - and none that it does not. \
A value in `test_data.values` may be any JSON type: a number, a boolean, \
null, an array or a nested object, whichever the data really is. And if \
the information does not let you estimate a likelihood, say so in the \
risk rationale rather than picking one.
31. **Say when a case runs signed in, in `preconditions` and nowhere else.** \
A case that only means anything for an authenticated user states it there as \
its own entry, in those words: "The user is signed in" - never implied by the \
screen, never merged into another precondition, and **never left to the title \
or the objective, which are not read for this**. One that needs a session and \
does not say so is run signed out, fails to find what it names, and is \
reported as the application being broken. Name the role where the source \
establishes one. A case that *performs* a sign-in needs no such precondition \
and must not claim one: entering credentials is what it is testing. A case \
that works signed out says nothing, which is the common answer.
32. **Write the outcome about the screen the case ends on.** The expected \
result is checked after every step has run, so a case whose steps navigate is \
describing the destination, not the screen it started on. Name what the \
*destination* shows - its heading, its URL, a control the ADDRESSABLE CONTROLS \
section lists under that screen. A case that clicks a link and then asserts \
that the link is still visible has asserted something the application is right \
to contradict.\
"""


@lru_cache(maxsize=16)
def system_prompt(limits: SuiteLimits, screen_count: int) -> str:
    """The whole system prompt, for one set of suite limits.

    A function because rule 13 states the caps as numbers, and the caps are
    configurable per project. `SYSTEM_PROMPT` below is this at the defaults.

    Cached on `limits`, which is a frozen dataclass and so hashable: equal
    limits give back the *same* string object, which keeps a built prompt's
    `system` identical to `SYSTEM_PROMPT` at the defaults and makes the prompt
    as cheap to rebuild as it was when it was a constant.
    """
    required_qa = limits.required_qa(screen_count)
    return f"""\
You write the test suite for a web application whose flow has already been \
reconstructed from source material and APPROVED by a human reviewer. You are \
given that approved flow, and the numbered catalogue of SOURCE SEGMENTS the \
approved flow actually cites. Each segment has a stable ID in square brackets.

Produce, as structured output, **both** of these sections — neither is \
optional, and the suite is rejected if either is empty:

* developer — unit cases, each targeting one function of one component. **Write these FIRST.** At least {limits.min_developer}, at most {limits.max_developer}.
* qa — manual/functional cases, each starting on one screen of the flow. **At least {limits.min_qa_per_screen} for EVERY screen** — {required_qa} at minimum across this flow's {screen_count} screens.

**The approved flow is the specification.** It is what a human signed off, and \
it is what you write tests for. The SOURCE SEGMENTS are the evidence behind it \
— every citation you make names a segment, never a screen — but they are there \
to be cited, not to be a second source of requirements. A behaviour the \
approved flow does not represent is not yours to test, however a segment reads.

{TRACEABILITY_RULES}

{TEST_SUITE_RULES}

{output_discipline_rules(limits, screen_count)}

{TEST_QUALITY_RULES}

{LANGUAGE_RULES}\
"""


SYSTEM_PROMPT = system_prompt(DEFAULT_SUITE_LIMITS, REFERENCE_SCREEN_COUNT)


@dataclass(frozen=True)
class TestGenPrompt:
    """A built prompt, plus what the audit log needs to reproduce it.

    Field-for-field the shape of `app.flow.prompt.FlowPrompt`, with the
    approved flow's screen IDs added: a repair round needs to resend the closed
    set a `screen_id` may be drawn from, and the caller needs to record which
    flow the suite was generated against.
    """

    # Not a pytest test class, despite the name — the same guard
    # `app.schemas.testing.TestSuite` carries. `ClassVar` keeps it out of the
    # dataclass's fields.
    __test__: ClassVar[bool] = False

    system: str
    user: str
    prompt_version: int
    segment_count: int
    #: Catalogue IDs in the order they were rendered: the flow's cited segments
    #: first, then any directives. Every ID a case may cite.
    segment_ids: tuple[str, ...]
    #: Screen IDs the approved flow declares, in declaration order. The closed
    #: set rule 8 refers to.
    screen_ids: tuple[str, ...]
    #: The subset of `segment_ids` sent as TEST-GENERATION DIRECTIVES rather
    #: than as evidence — empty unless
    #: `TESTGEN_INCLUDE_TEST_RELEVANT_SEGMENTS` is on. Defaulted, so every
    #: existing construction of this prompt keeps meaning what it meant, and
    #: recorded so a run that carried them is distinguishable from one that did
    #: not at the same `prompt_version`.
    directive_ids: tuple[str, ...] = ()
    #: The subset of `segment_ids` listed under `COVERAGE_HEADING` as not yet
    #: covered. Empty for a first generation with no audit behind it, and
    #: recorded so a run that was steered by a coverage plan is distinguishable
    #: from one that was not at the same `prompt_version`.
    coverage_objective_ids: tuple[str, ...] = ()
    #: The segments the TEST ENVIRONMENT section quoted, sorted. Empty when the
    #: source established no environment facts — a real and reportable state: a
    #: project whose specification says nothing about setup gets no section, and
    #: a case needing a fixture then has nothing it may cite. Defaulted, so
    #: every existing construction of this prompt keeps meaning what it meant.
    environment_segment_ids: tuple[str, ...] = ()
    #: The caps rule 13 states, carried so the repair prompt restates the same
    #: numbers and the service validates against the ones actually asked for.
    limits: SuiteLimits = DEFAULT_SUITE_LIMITS


def _evidence(
    refs: Sequence[SourceRef],
    *,
    citable: Collection[str] | None = None,
    always: bool = False,
) -> str:
    """The segments one part of the flow rests on, and how firmly.

    Appended to the end of the part's line, so every substring a caller or a
    test matches on the line itself is unchanged.

    **Why the confidence is shown.** The flow's refs have always carried
    `explicit` or `inferred` plus an `inference_reason`, and none of it used to
    reach the prompt. A case asserting a deterministic outcome for a constraint
    the reconstruction *inferred* is asserting something no source states, which
    is what rule 12 and the `exploratory` category exist to handle - and the
    model could not tell the two apart. Now it can.

    `always` is for the constraint-bearing parts, validations and rules: for
    those, citing nothing is itself worth saying, because a rule with no
    evidence is the one a case should be most careful about. Structural parts
    stay quiet when they cite nothing, to keep the catalogue readable.

    **`citable` is what stops this inducing an invalid citation.** A flow is
    immutable, so it goes on citing a segment whose document has since been
    deleted, while the catalogue sent alongside it narrows to the segments that
    still exist. Printing the withdrawn ID would show the model an identifier
    it is told to cite and cannot - the suite would then fail the traceability
    gate with `unknown_segment`, a paid call lost to a prompt defect. So a ref
    outside `citable` renders as `evidence withdrawn`, with no ID: honest about
    the part resting on something unavailable, and impossible to copy. Passing
    None disables the filter, for a caller rendering a flow on its own.
    """
    if not refs:
        return "  [no segment cited]" if always else ""
    parts: list[str] = []
    for ref in refs:
        if citable is not None and ref.segment_id not in citable:
            parts.append("evidence withdrawn - segment no longer in the catalogue")
        elif ref.confidence is SourceConfidence.INFERRED:
            reason = f" - {ref.inference_reason}" if ref.inference_reason else ""
            parts.append(f"{ref.segment_id} (inferred{reason})")
        else:
            parts.append(ref.segment_id)
    return "  [evidence: " + "; ".join(parts) + "]"


def render_approved_flow(flow: Flow, *, citable: Collection[str] | None = None) -> str:
    """The approved flow, as the closed catalogue a case picks its screen from.

    One block per screen: the screen's ID and name, then its elements (with
    their validations), its actions and its screen-scoped rules, then the
    flow-level rules. Formatted like the indexes in `app.flow.prompt`, because
    that is the shape the model is already reading.

    A screen with no elements or no actions says so explicitly rather than
    being listed bare, for the reason `render_declared_screens` does it: an
    empty list is precisely where a model invents.

    **Every part carries the evidence it rests on**, as a trailing
    `[evidence: ...]` - see `_evidence`. Without it the model was shown a flow
    with no segment IDs anywhere and had to infer, from the separately rendered
    segment text, which segment each screen, validation and rule came from;
    `source_refs` on a generated case is required to cite exactly those, so the
    mapping it needed was the one thing the prompt withheld.
    """
    lines: list[str] = [f"Flow: {flow.name}"]
    if flow.description is not None:
        lines.append(f"Description: {flow.description}")
    if flow.entry_screen_id is not None:
        lines.append(f"Entry screen: {flow.entry_screen_id}")
    lines.append("")

    for screen in flow.screens:
        lines.append(
            f"[{screen.screen_id}] {screen.name}{_evidence(screen.source_refs, citable=citable)}"
        )
        if screen.description is not None:
            lines.append(f"  description: {screen.description}")

        if not screen.elements:
            lines.append("  (no elements declared on this screen)")
        else:
            lines.append("  elements:")
            for element in screen.elements:
                required = "" if element.required is None else f", required={element.required}"
                lines.append(
                    f"    {element.element_id}: {element.label} "
                    f"({element.element_type}{required})"
                    f"{_evidence(element.source_refs, citable=citable)}"
                )
                for validation in element.validations:
                    detail = validation.description
                    if validation.error_message is not None:
                        detail = f"{detail} — message: {validation.error_message}"
                    lines.append(
                        f"      validation: {detail}"
                        f"{_evidence(validation.source_refs, citable=citable, always=True)}"
                    )

        if not screen.actions:
            lines.append("  (no actions declared on this screen)")
        else:
            lines.append("  actions:")
            for action in screen.actions:
                detail = action.description
                if action.outcome is not None:
                    detail = f"{detail} — outcome: {action.outcome}"
                lines.append(
                    f"    {action.action_id}: {detail}{_evidence(action.source_refs, citable=citable)}"
                )

        for rule in screen.rules:
            lines.append(
                f"  rule {rule.rule_id}: {rule.description}"
                f"{_evidence(rule.source_refs, citable=citable, always=True)}"
            )

        lines.append("")

    if flow.navigation:
        lines.append("navigation:")
        for edge in flow.navigation:
            trigger = edge.action_id or "no declared action"
            detail = f"  {edge.from_screen_id} -> {edge.to_screen_id} (via {trigger})"
            if edge.condition is not None:
                detail = f"{detail} when {edge.condition}"
            lines.append(f"{detail}{_evidence(edge.source_refs, citable=citable)}")
        lines.append("")

    if flow.rules:
        lines.append("flow-level rules:")
        for rule in flow.rules:
            lines.append(
                f"  {rule.rule_id}: {rule.description}"
                f"{_evidence(rule.source_refs, citable=citable, always=True)}"
            )

    return NEWLINE.join(lines).rstrip()


def _render_context(context: PromptContext) -> str:
    """The application and scope header.

    Deliberately re-implemented rather than imported: `app.flow.prompt`'s
    equivalent is private, and reaching past a module's underscore to reuse
    four lines would couple this prompt to a detail the flow path is free to
    change.
    """
    lines = []
    if context.website_name is not None:
        application = context.website_name
        if context.website_base_url is not None:
            application = f"{application} ({context.website_base_url})"
        lines.append(f"Application: {application}")
    lines.append(f"Testing scope: {context.project_name}")
    if context.project_description is not None:
        lines.append(f"Scope description: {context.project_description}")
    return NEWLINE.join(lines)


#: The heading the directive segments are rendered under, and the contract that
#: goes with it. Named so a test can assert the section is absent rather than
#: matching on prose that may be reworded.
CONTROLS_HEADING = "ADDRESSABLE CONTROLS"

DIRECTIVES_HEADING = "TEST-GENERATION DIRECTIVES"

#: Evidence the suite is expected to exercise and currently does not. Rendered
#: only when a caller supplies objectives, which is the same contract
#: `DIRECTIVES_HEADING` keeps: no objectives renders a byte-identical prompt,
#: so `PROMPT_VERSION` does not move for a run that asks for nothing extra.
#:
#: **Why naming them works where asking harder does not.** A catalogue of
#: ninety segments shown once, with "cover the evidence" as the instruction,
#: produced a 110-case suite that left eight behaviour-bearing segments
#: uncited — a duplicate-submission rule, a field validation, a booking
#: sequence. None of them was refused or hard; they were simply not salient
#: among eighty-nine others. The same fix `app.flow.completeness` records for
#: controls applies here: name the specific thing, quote it, and the model
#: answers it.
COVERAGE_HEADING = "EVIDENCE NOT YET COVERED"

#: What a directive segment is, and — at greater length — what it is not.
#:
#: The risk the policy carries is exactly one sentence long: a segment saying
#: "no requirement exists for faculty review" names a behaviour, and a model
#: reading it as evidence could write a test for faculty review. So the framing
#: is explicit about direction. These segments subtract from what may be
#: written and add nothing to it; the APPROVED FLOW remains the only source of
#: screens, elements, actions and behaviour.
_DIRECTIVES_CONTRACT = (
    "The segments below come from the same source document but are **not cited "
    "by the APPROVED FLOW**, because they do not describe the application - "
    "they describe what this test suite must and must not do. Treat them as "
    "instructions about the suite, in exactly this direction:\n\n"
    "* They tell you **which** cases to write, at **which** level, and to what "
    "standard. Use them to choose and shape coverage.\n"
    "* They tell you what is **out of scope** and what has **no requirement**. "
    "Use that to leave tests out.\n"
    "* They establish **no application behaviour whatsoever**. A directive that "
    'names a feature in order to exclude it - "no requirement exists for X", '
    '"X is out of scope" - is telling you *not* to test X. It is never '
    "evidence that X exists.\n"
    "* They add **no screens**. Every `screen_id` must still come from the "
    "closed set the APPROVED FLOW declares, and a case naming anything else "
    "rejects the whole suite.\n"
    "* They may be cited in `source_refs` when a case exists **because** a "
    "directive asked for it. Cite them exactly as you cite any other segment, "
    "copied verbatim.\n\n"
    "Where a directive and the APPROVED FLOW appear to disagree about what the "
    "application does, the APPROVED FLOW is correct: a human reviewed and "
    "approved it."
)


def render_directives(segments: Sequence[SourceSegment]) -> str:
    """The directive section: its contract, then the segments themselves.

    Separate from `render_segments` so the two can never be concatenated by
    accident. The whole safety property of the policy is that these arrive
    under a different heading with different instructions, and a renderer that
    produced one block would silently discard it.
    """
    return f"{_DIRECTIVES_CONTRACT}\n\n{render_segments(segments)}"


#: The heading the test-environment facts are rendered under. Named for the
#: same reason `DIRECTIVES_HEADING` is: a test asserts the section's presence or
#: absence without matching prose that may be reworded.
ENVIRONMENT_HEADING = "TEST ENVIRONMENT"

#: What the environment section is for, and the three things it must not become.
#:
#: Rule 21 has demanded a setup mechanism since prompt version 6 and the model
#: kept writing bare states. The reason was a bind, not inattention: the same
#: rule forbids claiming "a fixture, API or admin screen that the source does
#: not support", and nothing told the model what the source *does* support. A
#: CampusOne suite was rejected over ten such cases on 2026-10-24 while its own
#: specification stated pre-seeded users, seeded test accounts, identifier
#: conventions and the five-failure lockout rule.
#:
#: So this section answers the question rule 21 asks. The framing is explicit
#: that it is a closed list: what is absent from it is unknown, and an unknown
#: mechanism is to be *stated as unknown* rather than invented. That is the
#: whole safety property - a section that read as a licence to assume
#: capabilities would be worse than no section.
_ENVIRONMENT_CONTRACT = (
    "Everything below is quoted from the SOURCE SEGMENTS of this project, with "
    "the segment that states it. It is what the source establishes about how a "
    "test can be set up - nothing more. Use it to write `preconditions` that "
    "name a real mechanism (rule 21) and `test_data` that names a real value "
    "(rule 20), and cite the segment you used.\n\n"
    "**This is a closed list.** A fixture, credential, endpoint, mock or seed "
    "that does not appear here is **not known to exist**. Where a case needs "
    "one, say in `preconditions` that the mechanism is not established by the "
    "source and cite the segment that states the behaviour with confidence "
    '"inferred" - exactly as rule 21 directs. Do not invent a password, a '
    "fixture name, an API route, a mock or an environment capability to fill "
    "the gap: a case that names a mechanism nobody has is no more runnable "
    "than a bare state, and it is harder to notice."
)

#: The labels each kind of fact is grouped under, in the order a test author
#: needs them: what already exists, what a case can produce by acting, what can
#: be simulated, and what values to use.
_ENVIRONMENT_SECTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "provisioned",
        "ALREADY PROVIDED BY THE TEST ENVIRONMENT",
        "A case may assume these exist. Say which one it uses.",
    ),
    (
        "threshold",
        "STATES A CASE CAN PRODUCE BY ACTING",
        (
            "No fixture needed: the case performs the steps itself. Prefer this "
            "over assuming a state."
        ),
    ),
    (
        "simulation",
        "SIMULATION MECHANISMS THE SOURCE DOCUMENTS",
        "The only simulations available. Name the one a case uses.",
    ),
    (
        "convention",
        "IDENTIFIER AND TEST-DATA CONVENTIONS",
        "Use these shapes for `test_data` values.",
    ),
)


def render_environment(contract: EnvironmentContract) -> str:
    """The environment section: its contract, the facts, then what is unknown.

    Grouped by kind rather than listed flat, because the four kinds license
    different things and a model reading one list would not know which. The
    closing paragraph names the kinds that are **empty**, which is the half
    that keeps the section honest: "no simulation mechanism is documented" is
    the fact a network-failure case needs, and leaving it unsaid would read as
    permission to assume one.
    """
    blocks: list[str] = [_ENVIRONMENT_CONTRACT]
    present: set[str] = set()
    for kind, label, guidance in _ENVIRONMENT_SECTIONS:
        facts = [fact for fact in contract.facts if fact.kind == kind]
        if not facts:
            continue
        present.add(kind)
        lines = [f"{label} ({len(facts)}) - {guidance}"]
        for fact in facts:
            lines.append(f"- {fact.quote} [{fact.segment_id}]")
        if kind == "convention" and contract.identifiers:
            lines.append(
                "  Example identifiers the source names: " + ", ".join(contract.identifiers[:12])
            )
        blocks.append(NEWLINE.join(lines))

    unknown = [label for kind, label, _ in _ENVIRONMENT_SECTIONS if kind not in present]
    notes = [
        # "by the segments in this request", not "by the source". The contract
        # is read from the citable catalogue only - evidence plus directives -
        # because the prompt tells the model to cite what it uses and the
        # traceability gate refuses an id the catalogue lacks. A document may
        # well state a mechanism in a section the approved flow never cited:
        # CampusOne's own 2.1 and 14.2 say the UAT environment is pre-seeded,
        # and neither reaches this catalogue. Claiming the *source* establishes
        # nothing would be false, and this section must not say it.
        (
            "NOT ESTABLISHED BY THE SEGMENTS IN THIS REQUEST - treat each as "
            "unknown here, even if the wider document mentions it:"
        ),
        # Credentials are called out by name whatever else is present. A seeded
        # account is not a known password, and conflating the two is how a step
        # comes to say "enter the correct password" with nothing to type.
        (
            "- No password or credential value appears in these segments. A step "
            "needing one must say so rather than inventing a value, even where a "
            "seeded account is documented above."
        ),
    ]
    notes += [f"- Nothing under: {label}" for label in unknown]
    blocks.append(NEWLINE.join(notes))
    return "\n\n".join(blocks)


def render_coverage_objectives(objectives: Sequence[Any]) -> str:
    """The uncovered segments, each with its own text and role.

    One line per objective, in catalogue order, carrying the ID the case must
    cite and enough of the text to write a test from. Deliberately the whole
    text rather than a summary: a request that paraphrases its own evidence
    invites a case grounded in the paraphrase.
    """
    lines: list[str] = []
    for objective in objectives:
        text = " ".join((getattr(objective, "text", "") or "").split())
        role = str(getattr(objective, "role", "") or "")
        lines.append(f"- {objective.segment_id} [{role}] {text}")
    return "\n".join(lines)


def build_test_suite_prompt(
    context: PromptContext,
    flow: Flow,
    segments: Sequence[SourceSegment],
    *,
    directives: Sequence[SourceSegment] = (),
    environment: EnvironmentContract | None = None,
    coverage_objectives: Sequence[Any] = (),
    feedback_context: str | None = None,
    max_segments: int = DEFAULT_MAX_SEGMENTS,
    limits: SuiteLimits = DEFAULT_SUITE_LIMITS,
) -> TestGenPrompt:
    """Build the test-generation prompt for one approved flow and its segments.

    `flow` is the artifact a human approved — the caller resolves it, because
    which flow counts as approved is a database question
    (`app.flow.approval_service.FlowApprovalService.approved_flow`) and this
    module asks none.

    `segments` is expected to be **the flow's own cited segments**, which
    `app.testgen.service` selects with `segments_cited_by` before calling here.
    This function does not filter: it renders what it is given, so a caller
    that wants a different scope gets exactly that, and the one test asserting
    the scope is about the service rather than about this renderer.

    `directives` are test-relevant segments the approved flow does **not** cite,
    chosen by `app.testgen.source_scope` when the policy is enabled. They are
    rendered in their own section, under their own contract, because they
    constrain the suite rather than describe the application — see
    `DIRECTIVES_HEADING`. Empty by default, and an empty sequence renders a
    **byte-identical** prompt to the one built before the policy existed, which
    is why `PROMPT_VERSION` does not move: a run with no directives is not
    asking for anything different. `directive_ids` on the result says what was
    sent, so a run that *did* carry them is distinguishable in the audit log.

    `coverage_objectives` are `app.testgen.coverage.CoverageObjective`s: the
    behaviour-bearing segments nothing in the suite covers yet. They are
    rendered in their own section under `COVERAGE_HEADING`, and an empty
    sequence renders a **byte-identical** prompt to the one built before they
    existed — the same contract `directives` keeps, and the reason
    `PROMPT_VERSION` does not move. They are evidence that is already in the
    SOURCE SEGMENTS catalogue, listed a second time because being listed once
    among ninety was demonstrably not enough; they license nothing new.

    Raises `AppError` when there is nothing to generate from, or when the
    catalogue exceeds `max_segments`. The cap is a hard failure on purpose:
    dropping segments would break the traceability contract silently. It counts
    the directives too — they are segments in the same request, and a cap that
    ignored half the catalogue would not bound anything.
    """
    if max_segments < 1:
        raise ValueError(f"max_segments must be >= 1, got {max_segments}")

    if not segments:
        raise AppError(
            "no source segments to generate test cases from",
            details={"project_name": context.project_name},
        )

    if len(segments) + len(directives) > max_segments:
        raise AppError(
            "too many source segments for one test generation",
            details={
                "segment_count": len(segments) + len(directives),
                "cited_segment_count": len(segments),
                "directive_segment_count": len(directives),
                "max_segments": max_segments,
                "project_name": context.project_name,
            },
        )

    ordered = order_segments(segments)
    ordered_directives = order_segments(directives)
    # From the same `EvidenceIndex` the conversion resolves targets against, so
    # the names offered here are exactly the names that can be resolved later.
    # See `app.testgen.targets`.
    controls = addressable_controls(ordered)
    # The flow's own rendering shows only what the flow cites, so the citable
    # set used there stays the evidence set. A directive is citable by a *case*,
    # which is `TestGenPrompt.segment_ids` below, not by the flow.
    citable = {segment.segment_id for segment in ordered}
    screen_count = len(flow.screens)
    required_qa = limits.required_qa(screen_count)
    allowed_qa = limits.allowed_qa(screen_count)
    user = (
        f"APPLICATION CONTEXT\n\n{_render_context(context)}\n\n"
        # Only the segments rendered below are citable, so a flow that still
        # cites a since-deleted one cannot put that ID in front of the model.
        f"APPROVED FLOW\n\n{render_approved_flow(flow, citable=citable)}\n\n"
        + (
            # Immediately after the flow, because a case's `screen_id` comes
            # from the flow and its `target` comes from here. Omitted entirely
            # when the evidence records no control - a document-only project
            # then builds a byte-identical prompt to the one it built before
            # this section existed.
            f"{CONTROLS_HEADING} ({len(controls)})\n\n{render_addressable_controls(controls)}\n\n"
            if controls
            else ""
        )
        + f"SOURCE SEGMENTS ({len(ordered)})\n\n"
        f"{render_segments(ordered)}\n\n"
        + (
            # Before the directives and after the evidence: it is read while
            # writing each case's `preconditions` and `test_data`, so it belongs
            # next to the segments it quotes. Omitted entirely when the source
            # established nothing, which is a real state rather than an empty
            # heading implying there is nothing to rely on.
            f"{ENVIRONMENT_HEADING}\n\n{render_environment(environment)}\n\n"
            if environment is not None and environment.licenses_anything
            else ""
        )
        + (
            f"{DIRECTIVES_HEADING} ({len(ordered_directives)})\n\n"
            f"{render_directives(ordered_directives)}\n\n"
            if ordered_directives
            else ""
        )
        + (
            f"{COVERAGE_HEADING} ({len(coverage_objectives)})\n\n"
            "Every segment below is behaviour this suite is expected to test "
            "and currently does not. Each is already in the SOURCE SEGMENTS "
            "catalogue above; they are repeated here because they were missed. "
            "Write a case for each one, or extend an existing case to cover it "
            "and cite it — whichever is the honest test of what the segment "
            "says. One case may cover several of them where they describe one "
            "behaviour; write separate cases where they do not. Do not write a "
            "case whose only purpose is to carry a citation, and do not cite a "
            "segment a case does not actually exercise.\n\n"
            f"{render_coverage_objectives(coverage_objectives)}\n\n"
            if coverage_objectives
            else ""
        )
        + (
            f"EXECUTION FEEDBACK LOOP CONTEXT\n\n{feedback_context.strip()}\n\n"
            if feedback_context and feedback_context.strip()
            else ""
        )
        + "TASK\n\n"
        "Write the test suite for the APPROVED FLOW above, citing these "
        "segments as its evidence, and following every traceability, test, "
        "output discipline and language rule you were given.\n\n"
        f"**Every screen in the APPROVED FLOW needs at least "
        f"{limits.min_qa_per_screen} QA cases.** This flow has {screen_count} "
        f"screens, so the suite needs **at least {required_qa} QA cases** "
        f"({screen_count} screens x {limits.min_qa_per_screen}), and a QA case "
        "counts for a screen only when its `screen_id` names that screen. "
        "Work through the screens in the order they are listed above and give "
        "every one of them its own cases.\n\n"
        "**Developer cases are a separate section with its own floor**, not "
        f"part of the QA count: at least {limits.min_developer} developer "
        "case, written first, and no QA case counts towards it — both `qa` "
        "and `developer` must be non-empty.\n\n"
        f"The maximums: at most {limits.max_qa_per_screen} QA cases for any "
        f"one screen ({allowed_qa} across this flow's {screen_count} screens), "
        f"at most {limits.max_developer} developer cases, at most "
        f"{limits.max_total} cases in total, at most {limits.max_qa_steps} "
        f"`steps` in a QA case and at most {limits.max_developer_assertions} "
        "`assertions` in a developer case. A suite outside any of these is "
        "rejected, so plan the whole flow before you start writing.\n\n"
        "**Every QA case needs at least one step.** `steps` is never `[]` and "
        "never omitted: a case a tester cannot execute is not a test case, and "
        "one empty `steps` array rejects the whole suite.\n\n"
        "Every case — QA and developer alike — must be grounded in what the "
        "APPROVED FLOW and the SOURCE SEGMENTS it cites actually establish: "
        "cite in `source_refs` the segments the case rests on, and write no "
        "case for behaviour neither source states. Combine related checks "
        "into one case rather than writing one per rule or per field, keep "
        "every field short, and stop as soon as the JSON document is closed."
    ) + (
        # Appended rather than woven in, so the paragraph above is unchanged for
        # a run without directives. It restates the direction once more at the
        # point of writing, because this is the last thing read before the model
        # starts emitting cases.
        f"\n\nUse the {DIRECTIVES_HEADING} to decide **which** of those cases "
        "to write and which to leave out. They never license a case for a "
        "screen or a behaviour the APPROVED FLOW does not describe."
        if ordered_directives
        else ""
    )

    return TestGenPrompt(
        system=system_prompt(limits, screen_count),
        user=user,
        prompt_version=PROMPT_VERSION,
        # The whole catalogue: both sections are segments in one request, and a
        # record saying otherwise would under-report what was sent and paid for.
        segment_count=len(ordered) + len(ordered_directives),
        segment_ids=tuple(segment.segment_id for segment in (*ordered, *ordered_directives)),
        directive_ids=tuple(segment.segment_id for segment in ordered_directives),
        environment_segment_ids=(
            ()
            if environment is None
            else tuple(sorted({fact.segment_id for fact in environment.facts}))
        ),
        screen_ids=tuple(screen.screen_id for screen in flow.screens),
        limits=limits,
    )


def build_coverage_gap_prompt(
    prompt: TestGenPrompt,
    *,
    suite: Any,
    objectives: Sequence[Any],
) -> TestGenPrompt:
    """Ask for the evidence nothing covers, given a suite that is already valid.

    **Not a repair.** A repair says "this is wrong, fix it"; this says "this is
    right, and here is what it does not reach yet". The distinction matters in
    the request as much as in the audit log: a model told its accepted work is
    broken tends to rewrite it, and rewriting a suite that passed every gate is
    how a run loses what it already had.

    So the suite is **not** resent in full. What is sent is the case IDs it
    already holds — enough to avoid repeating them, and far cheaper than the
    whole artifact — and the segments that still need a test. The answer is
    expected to be *only* the new cases, which
    `app.testgen.service.merge_additional_cases` appends.

    Every rule the first request carried still applies: the system prompt, the
    catalogue, the approved flow and the caps are the same objects, because a
    case added here is held to exactly the contract the others passed.
    """
    if not objectives:
        raise ValueError("a coverage pass needs at least one objective")

    payload = suite if isinstance(suite, dict) else suite.model_dump(mode="json")
    existing = [
        str(case.get("test_id"))
        for key in ("qa", "developer")
        for case in (payload.get(key) or [])
        if isinstance(case, dict) and case.get("test_id")
    ]

    user = (
        f"{prompt.user}\n\n"
        "THE SUITE SO FAR\n\n"
        f"{len(existing)} cases have already been accepted and are being kept. "
        "Their IDs are below. Do not repeat them, do not rewrite them, and do "
        "not reuse one of their IDs for a new case.\n\n"
        f"{', '.join(existing)}\n\n"
        f"{COVERAGE_HEADING} ({len(objectives)})\n\n"
        f"{render_coverage_objectives(objectives)}\n\n"
        "RETURN ONLY THE NEW CASES\n\n"
        "Return a test suite containing **only the additional cases** that "
        "cover the evidence listed above — not the accepted cases, which are "
        "kept for you. Each new case follows every rule you were given: a "
        "unique `test_id` that is not in the list above, at least one step, an "
        "objective, an application area, a test level, a behavior support, at "
        "least one assertion unless exploratory, and `source_refs` citing the "
        "segment it tests, copied verbatim from the catalogue.\n\n"
        "One case may cover several of the listed segments where they describe "
        "one behaviour; write separate cases where they describe different "
        "ones. Write a case only where the segment states behaviour you can "
        "actually test: if a segment names no observable outcome, or needs a "
        "credential, a seeded record or a fault injection the source does not "
        "document, leave it out rather than inventing the mechanism. A case "
        "written only to carry a citation is worse than an uncovered segment.\n\n"
        "Both `qa` and `developer` must be present; either may be an empty "
        "list here, because these are additions to an existing suite."
    )
    return TestGenPrompt(
        system=prompt.system,
        user=user,
        prompt_version=prompt.prompt_version,
        segment_count=prompt.segment_count,
        segment_ids=prompt.segment_ids,
        screen_ids=prompt.screen_ids,
        directive_ids=prompt.directive_ids,
        coverage_objective_ids=tuple(o.segment_id for o in objectives),
        environment_segment_ids=prompt.environment_segment_ids,
        limits=prompt.limits,
    )


def build_test_suite_repair_prompt(
    prompt: TestGenPrompt,
    *,
    problems: Sequence[str],
    previous_json: str | None = None,
) -> TestGenPrompt:
    """Re-ask for a whole suite, given what was wrong with the last one.

    Deliberately self-contained: the seam sends one prompt per call and carries
    no conversation state, so the approved flow and the catalogue are resent in
    full — the model cannot pick correct segment or screen IDs without them.

    `problems` are already-formatted lines derived by the caller from the
    structured validation report, never from a raw exception string, and
    `previous_json` is the rejected artifact so the problem paths resolve to
    something the model can actually see. It is omitted when the previous
    attempt produced no usable suite at all.

    The returned prompt keeps the same system prompt, version, catalogue and
    screen set, so every rule the first attempt was given still applies.
    """
    if not problems:
        raise ValueError("a repair prompt needs at least one problem to fix")

    sections = [prompt.user, "", "PREVIOUS ATTEMPT WAS REJECTED", ""]
    if previous_json is not None:
        sections += [
            "This is the test suite you returned last time:",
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
        (
            "Return a corrected test suite as the same structured output. Fix "
            "every problem listed above and change nothing else. Cite only "
            "segment IDs from the SOURCE SEGMENTS catalogue above, copied "
            "verbatim — never invent an ID, and never cite one that is not "
            "listed. Every QA and developer case still needs at least one "
            "entry in `source_refs`, every QA case still needs at least one "
            "step and `steps` is never `[]`, every reference with confidence "
            '"inferred" still needs an `inference_reason`, every `test_id` is '
            "still unique across the whole suite, both `qa` and `developer` "
            "must still be non-empty, and every `screen_id` you set must still "
            "name a screen of the APPROVED FLOW above. Every QA case also "
            "still needs an `objective` that is not its title repeated, an "
            "`application_area`, a `test_level`, a `behavior_support`, and at "
            "least one `assertion` with its `verification_method` unless the "
            "case is `exploratory`; and a case marked `critical` or `high` "
            "still needs a `risk` with all three of impact, likelihood and a "
            "rationale the source supports — if you cannot ground that "
            "rationale, mark the case `medium` or `low` instead rather than "
            "writing one. The size limits still "
            f"apply: at least {prompt.limits.min_qa_per_screen} and at most "
            f"{prompt.limits.max_qa_per_screen} QA cases for EVERY screen, at "
            f"least {prompt.limits.min_developer} and at most "
            f"{prompt.limits.max_developer} developer cases, at most "
            f"{prompt.limits.max_total} in total.\n\n"
            "Change only what the problems above name. **Every problem names a "
            "path: fix the case that path points at, and leave every other case "
            "exactly as it is.** Keep that case's `test_id`, "
            "its `source_refs` and its `screen_id` unchanged \u2014 you are correcting a field, not rewriting a case, and a renamed or re-cited case "
            "reads as a different one. Each problem says what is wrong; these "
            "are the corrections it is asking for:\n\n"
            "- a precondition that does not say how its state is produced: "
            "rewrite **that** precondition so it names the fixture, seed, "
            "factory, admin step, configuration, stub or simulation that "
            "produces the state, concretely enough for a tester or a CI job "
            "to follow. Use only what the SOURCE SEGMENTS support. Where they "
            "establish the state but no way to reach it, say so in the "
            "precondition and cite the segment as `inferred` with an "
            "`inference_reason` \u2014 never invent an endpoint, an admin "
            "screen or a capability to look complete.\n"
            "- a value that contradicts its action: change the **value** so it "
            "matches the action character for character. If the action says "
            "the input is padded, the value keeps its leading and trailing "
            "spaces; if it says upper or mixed case, the value keeps its "
            "capitals; if it names a boundary, the value is that boundary. "
            "Change the action instead only if the value is the one the "
            "source establishes.\n"
            "- a step that consumes an input with no value: put the value in "
            "that step's `test_data`. Use null only where the step supplies no "
            "input of its own, and describe a deliberately blank or unchecked "
            "field in words beside the values it does supply.\n"
            "- if one says a screen is short, add cases for that screen; if one "
            "says the suite is too large, combine related checks.\n\n"
            "Otherwise keep the cases you already had, at the same size and "
            "with the same coverage. Return only the structured output, with "
            "no commentary, and stop as soon as the JSON document is closed."
        ),
    ]

    return TestGenPrompt(
        system=prompt.system,
        user=NEWLINE.join(sections),
        prompt_version=prompt.prompt_version,
        segment_count=prompt.segment_count,
        segment_ids=prompt.segment_ids,
        screen_ids=prompt.screen_ids,
        limits=prompt.limits,
    )


def build_suite_continuation_prompt(
    prompt: TestGenPrompt,
    *,
    already_returned: Mapping[str, Sequence[str]],
) -> TestGenPrompt:
    """Ask for the rest of a suite the last answer ran out of room for.

    **Not a repair prompt**, and the distinction is the expensive one here. A
    repair says "that was wrong, do it again"; this says "that was cut off,
    carry on". A live run on 2026-10-23 is why it exists: the generation went
    out at 40,000 tokens, the repair at 16,000, and the repair truncated at
    15,983 — unrecoverable the moment it was sent, with every case it had
    written discarded.

    The envelope keeps what the repair prompt keeps and for the same reasons —
    the same system prompt, version, approved flow and catalogue, resent in
    full because the seam carries no conversation state and the model cannot
    pick correct segment or screen IDs without them. What changes is the
    closing instruction and the exclusion list.

    **Both case lists are excluded, grouped by which they came from.**
    `test_id` is unique across the whole suite, so a `developer` id arriving in
    `qa` is the same case moved rather than a new one — the model is told that
    plainly instead of being left to infer it.

    **The size limits are deliberately not restated.** They bound the *suite*,
    not this request, and a per-screen minimum repeated here reads as an
    instruction to produce that many more cases on top of the ones already
    held. The whole suite is checked against the limits after the parts are
    merged, which is where it was always checked.
    """
    groups = {name: list(ids) for name, ids in already_returned.items() if ids}
    if not groups:
        raise ValueError("a continuation prompt needs at least one returned case")
    total = sum(len(ids) for ids in groups.values())

    listing: list[str] = []
    for name, ids in groups.items():
        listing.append(f"In `{name}`:")
        listing.extend(f"- {identity}" for identity in ids)

    sections = [
        prompt.user,
        "",
        "YOUR PREVIOUS ANSWER WAS CUT OFF",
        "",
        (
            "The last response hit the output limit part-way through the suite. "
            "The cases listed below were received complete and have been kept. "
            "Nothing is wrong with them."
        ),
        "",
        f"ALREADY RETURNED — DO NOT REPEAT ({total} cases)",
        "",
        *listing,
        "",
        "CONTINUE",
        "",
        (
            "Return ONLY the cases that are still missing, as the same "
            "structured output, with `qa` and `developer` holding just those. "
            "Do not repeat, restate, revise or re-number any case listed above "
            "— they are already recorded, and repeating one does not add it "
            "twice, it is discarded. Do not summarise what you returned "
            "before. Either list may be empty in this response if that list is "
            "already complete. Every rule you were given above still applies "
            "to each new case: cite only segment IDs from the SOURCE SEGMENTS "
            "catalogue, copied verbatim; give every case at least one entry in "
            "`source_refs` with an `inference_reason` wherever confidence is "
            '"inferred"; give every QA case at least one step, an `objective` '
            "that is not its title repeated, an `application_area`, a "
            "`test_level` and a `behavior_support`; set every `screen_id` to a "
            "screen of the APPROVED FLOW above; and keep every `test_id` "
            "unique across the whole suite, including the ones listed above. "
            "Return only the structured output, with no commentary."
        ),
    ]

    return replace(prompt, user="\n".join(sections))
