"""A deterministic stand-in for a provider, for local verification only.

**Why this exists.** Every other way to exercise `POST /api/v1/projects/{id}/tests`
end to end sends a real, paid request to a real model. That makes the one
workflow a reviewer most needs to walk through by hand — approved flow ->
generated draft -> findings -> review -> approval -> Phase 2 — the one workflow
they cannot try without spending the project's budget. The test suite has had
`tests.fakes.FakeProvider` since M1, but it is injected directly into a service
constructor and so is reachable only from pytest, never from the running API.

**What it is not.** It is not a second test generator and it invents nothing.
It reads the screen IDs and segment IDs *out of the prompt it was handed* and
emits a suite that cites exactly those, so every `screen_id` and every
`source_refs` entry is one the caller's own approved flow and catalogue already
contain. It has no knowledge of any application, makes no claim about any
behaviour, and its expected results are deliberately generic. A suite it
produces is a shape to walk the pipeline with, not a suite anyone should
review as work.

**Why it cannot reach production.** Two independent, deliberate conditions, both
required:

* `LLM_PROVIDER` must be the explicit value `offline-fake`, which no real
  deployment configures by accident, and
* `APP_ENV` must be `development`; staging and production raise `LLMError` at
  construction, before any suite exists.

It also logs a warning every time it answers, so a process running on it is
never quietly mistaken for one talking to a model. `app.llm.factory` applies the
env check, so the guard cannot be bypassed by importing this module directly and
building it — see `test_llm_offline_provider.py`, which pins both conditions.
"""

import logging
import re
from typing import Any

from app.config import Settings
from app.core.errors import LLMError
from app.llm.base import LLMProvider, LLMResult, LLMUsage, SchemaT

logger = logging.getLogger(__name__)

#: The name an operator sets `LLM_PROVIDER` to. Deliberately not "fake": it
#: reads as a mode nobody enables without meaning to.
PROVIDER_NAME = "offline-fake"

#: Reported as the model on every call, so a stored `llm_calls` row and a
#: suite's telemetry both say plainly what produced them.
MODEL_NAME = "offline-fake-provider"

#: `[id] Name` at the start of a line, which is how `render_approved_flow`
#: writes a screen and how `render_segment` writes a catalogue entry. The two
#: are told apart by which prompt section they fall in, never by their shape.
_BRACKETED = re.compile(r"^\[([^\]\s]+)\]", re.MULTILINE)

#: A line of the ADDRESSABLE CONTROLS section: two spaces, a role, a quoted
#: accessible name. Written by `app.testgen.targets.render_addressable_controls`.
_CONTROL_LINE = re.compile(r'^  (?P<role>[a-z]+): "(?P<name>[^"]+)"$', re.MULTILINE)

#: The screen heading that groups them.
_CONTROL_SCREEN = re.compile(r"^screen `(?P<key>[^`]+)`$", re.MULTILINE)

#: An element line of the APPROVED FLOW section, which is the vocabulary a
#: project with no capture has: `    element-id: Label (type, ...)`.
_FLOW_ELEMENT = re.compile(
    r"^    (?P<id>[A-Za-z][\w.-]*): .+? \((?P<type>[a-z_]+)[,)]", re.MULTILINE
)

#: Flow element types that take typed text, mirroring `_TEXT_ROLES`.
_TEXT_ELEMENT_TYPES = frozenset(
    {
        "text_input",
        "textbox",
        "text_area",
        "textarea",
        "email_input",
        "password_input",
        "number_input",
        "numeric_input",
        "date_input",
        "search_input",
        "dropdown",
        "select",
        "combobox",
    }
)

#: One QA case per shape, five per screen, which is `min_qa_per_screen`. The
#: categories are chosen so the suite also probes a declared validation or rule
#: rather than only confirming it - see `app.testgen.analysis.behaviour_coverage`.
#: Each shape differs in substance, not by a value, so `_duplicate_problems`
#: has nothing to object to.
_QA_SHAPES: tuple[tuple[str, str, str, str], ...] = (
    (
        "positive",
        "completes its primary action with valid input",
        "Enter the required value",
        "The action completes and the resulting screen is shown",
    ),
    (
        "validation",
        "rejects input that fails a declared validation",
        "Enter a value that breaks the stated rule",
        "The action is refused and the validation message is shown",
    ),
    (
        "negative",
        "refuses the action when a declared rule forbids it",
        "Attempt the action in the state the rule forbids",
        "The action is refused and nothing is changed",
    ),
    (
        "edge",
        "holds at the boundary of a declared limit",
        "Enter the value at the stated limit",
        "The limit is enforced exactly at the boundary",
    ),
    (
        "business_rule",
        "applies the declared rule for this screen",
        "Perform the action the rule governs",
        "The outcome the rule states is applied",
    ),
)


#: Carried on every generated case, so a stored suite says what made it even
#: when it is read far from the process that produced it.
_OFFLINE_NOTE = (
    "Generated by the OFFLINE FAKE provider. No model was called and no source "
    "was read: this case is a pipeline fixture, not reviewable test design."
)


class OfflineProvider(LLMProvider):
    """Answers a test-generation prompt from the prompt's own identifiers.

    Construct it through `app.llm.factory.get_provider`, which applies the
    environment guard. Anything other than a test-suite schema raises
    `LLMError`: flow reconstruction, repair and transcription are not stubbed,
    and silently returning an empty artifact for them would be worse than
    refusing.
    """

    def __init__(self, *, settings: Settings) -> None:
        self._settings = settings

    def generate_structured(
        self,
        *,
        schema: type[SchemaT],
        prompt: str,
        system: str | None = None,
        model: str | None = None,
        max_output_tokens: int | None = None,
        purpose: str | None = None,
        thinking_level: str | None = None,
    ) -> LLMResult[SchemaT]:
        if "qa" not in schema.model_fields or "developer" not in schema.model_fields:
            raise LLMError(
                "the offline provider only answers test-suite generation",
                details={
                    "schema": schema.__name__,
                    "purpose": purpose,
                    "provider": PROVIDER_NAME,
                    # Read by `app.diagnostics`: a configuration limit, raised
                    # before any call, which no retry can get past.
                    "unsupported_by_provider": True,
                },
            )

        screens, segments = _identifiers(prompt)
        if not screens or not segments:
            raise LLMError(
                "the offline provider found no screen or segment ids in the prompt",
                details={
                    "screens_found": len(screens),
                    "segments_found": len(segments),
                    "purpose": purpose,
                    "provider": PROVIDER_NAME,
                },
            )

        logger.warning(
            "answering %s with the OFFLINE FAKE provider: no model was called, and "
            "the suite is a deterministic shape, not reviewable work",
            purpose,
        )
        # The recorded controls where a capture exists, and the approved
        # flow's own elements where it does not. Either way the fixture emits
        # only identifiers the prompt handed it.
        vocabulary = _offered_controls(prompt) or _flow_elements(prompt)
        payload = _suite(screens, segments, vocabulary)
        try:
            parsed = schema.model_validate(payload)
        except Exception as exc:
            # A real provider raises `LLMError` when its output does not
            # validate; this fixture cannot be allowed to fail more quietly
            # than the thing it stands in for.
            raise LLMError(
                "the offline provider's fixture did not validate against the requested schema",
                details={"schema": schema.__name__, "provider": PROVIDER_NAME},
            ) from exc

        return LLMResult(
            parsed=parsed,
            provider=PROVIDER_NAME,
            model=model or MODEL_NAME,
            usage=LLMUsage(),
            latency_ms=0,
            stop_reason="end_turn",
            response_metadata={"offline": True, "model_called": False},
        )


def _identifiers(prompt: str) -> tuple[list[str], list[str]]:
    """The screen IDs and segment IDs the prompt itself declares.

    Split on the section headers `build_test_suite_prompt` writes, so a
    bracketed ID is read as a screen or as a segment by where it appears and
    never by guessing from its shape - the two formats are not reliably
    distinguishable, and mixing them up would cite a screen as evidence.
    """
    flow_at = prompt.find("APPROVED FLOW")
    segments_at = prompt.find("SOURCE SEGMENTS")
    task_at = prompt.find("TASK")
    if not 0 <= flow_at < segments_at < task_at:
        return ([], [])

    screens = _BRACKETED.findall(prompt[flow_at:segments_at])
    segments = _BRACKETED.findall(prompt[segments_at:task_at])
    # Order-preserving dedupe: a screen is listed once, but be explicit.
    return (list(dict.fromkeys(screens)), list(dict.fromkeys(segments)))


#: Roles that take typed text, so the fixture knows which step shape a control
#: can carry. Anything else is clicked.
_TEXT_ROLES = frozenset({"textbox", "searchbox", "combobox"})


def _offered_controls(prompt: str) -> list[tuple[str, str]]:
    """The `(role, name)` pairs the ADDRESSABLE CONTROLS section offers, in order.

    Read for the same reason the screen and segment IDs are: so the fixture
    emits only identifiers it was given. The role matters as well as the name,
    because a case is emitted only when *every* step resolves - so asking a
    button to accept typed text withholds the whole case.

    Empty when the prompt carries no such section, which is what a
    document-only project produces; the steps then carry no target, exactly as
    they did before this existed.
    """
    at = prompt.find("ADDRESSABLE CONTROLS")
    if at < 0:
        return []
    end = prompt.find("SOURCE SEGMENTS", at)
    section = prompt[at : end if end > at else len(prompt)]
    found = [
        (match.group("role"), match.group("name")) for match in _CONTROL_LINE.finditer(section)
    ]
    return list(dict.fromkeys(found))


def _flow_elements(prompt: str) -> list[tuple[str, str]]:
    """The elements the APPROVED FLOW declares, as `(role-ish, element id)`.

    The vocabulary a project with no capture has. The id is what a `target`
    names - `app.testgen.phase2.evidence.LocatorIndex.declared` resolves an
    element id outright - and the declared type says whether it is typed into.
    """
    flow_at = prompt.find("APPROVED FLOW")
    if flow_at < 0:
        return []
    end = prompt.find("SOURCE SEGMENTS", flow_at)
    section = prompt[flow_at : end if end > flow_at else len(prompt)]
    found = [
        ("textbox" if match.group("type") in _TEXT_ELEMENT_TYPES else "button", match.group("id"))
        for match in _FLOW_ELEMENT.finditer(section)
    ]
    return list(dict.fromkeys(found))


def _suite(
    screens: list[str],
    segments: list[str],
    controls: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """A schema-valid suite citing only the identifiers that were supplied.

    Five QA cases per screen and one developer case, which are the floors
    `app.testgen.prompt.SuiteLimits` states. Every case leaves `status` unset,
    so it defaults to `NOT_RUN`: this provider has executed nothing and says so.

    `controls` are the accessible names the prompt's ADDRESSABLE CONTROLS
    section offered. Used as a step's `target` and named in the assertion, so
    the fixture exercises target resolution instead of stopping short of it.
    Absent - a document-only project - the steps carry no target, which is
    what this fixture emitted before the section existed.
    """
    qa: list[dict[str, Any]] = []
    for screen_index, screen_id in enumerate(screens):
        for shape_index, (category, what, action, outcome) in enumerate(_QA_SHAPES):
            segment = segments[(screen_index + shape_index) % len(segments)]
            offered = controls or []
            # One control per case, and the step shape follows its role: a
            # textbox is typed into, anything else is clicked. Picking by role
            # rather than asking every control to accept text is what lets the
            # whole case resolve.
            picked = (
                offered[(screen_index * len(_QA_SHAPES) + shape_index) % len(offered)]
                if offered
                else ("", "")
            )
            role, targeted = picked
            typed = role in _TEXT_ROLES
            qa.append(
                {
                    "test_id": f"QA-{screen_index + 1:02d}-{shape_index + 1:03d}",
                    "title": f"{screen_id} {what}",
                    "category": category,
                    "screen_id": screen_id,
                    "steps": [
                        (
                            {
                                "action": f"Enter the required value in {targeted}",
                                "target": targeted,
                                "test_data": "offline-fixture-value",
                            }
                            if typed
                            else {
                                "action": f"Click the {targeted} control",
                                "target": targeted,
                            }
                        )
                        if targeted
                        else {"action": action, "test_data": "offline-fixture-value"},
                    ],
                    "expected_result": f"{outcome} on {screen_id}",
                    # The semantic-completeness gate requires an assertion on
                    # every non-exploratory QA case, so the fixture carries
                    # one - a suite it produces has to pass the same bar a
                    # real generation does, or the runbook would be walking a
                    # path the real provider cannot.
                    "assertions": [
                        (
                            {
                                "assertion": f"The {targeted} control is visible.",
                                "verification_method": "element state",
                            }
                            if targeted
                            else {
                                "assertion": f"{outcome} on {screen_id}",
                                "verification_method": "screen text",
                            }
                        )
                    ],
                    "objective": f"{what} on {screen_id}",
                    "application_area": f"the {screen_id} screen",
                    "test_level": "UI",
                    # The fixture read no source, so its expectations are
                    # derived at best - never `explicit`, which would claim the
                    # source states an outcome nothing here has read.
                    "behavior_support": "derived",
                    "priority": "medium" if shape_index else "high",
                    "risk": (
                        None
                        if shape_index
                        else {
                            "impact": f"{screen_id} is part of the approved flow",
                            "likelihood": "medium",
                            "rationale": (
                                "offline fixture: no source was read, so this "
                                "rationale asserts nothing about the application"
                            ),
                        }
                    ),
                    "notes": [_OFFLINE_NOTE],
                    "source_refs": [{"segment_id": segment, "confidence": "explicit"}],
                }
            )

    developer = [
        {
            "test_id": "UT-001",
            "title": "the offline fixture's placeholder unit case",
            # No symbols: nothing was inspected, so there is nothing truthful
            # to name. `component`, `function_under_test` and `framework` are
            # optional precisely so a case in this position can say nothing
            # rather than invent a plausible-looking function.
            "grounding": "discovery_required",
            "setup": [],
            "assertions": ["offline_fixture() is True"],
            "mocks_needed": [],
            "screen_id": None,
            "source_refs": [{"segment_id": segments[0], "confidence": "explicit"}],
        }
    ]
    return {"qa": qa, "developer": developer}
