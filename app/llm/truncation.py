"""What a response that ran out of room managed to produce, measured.

**The gap this fills.** A `MAX_TOKENS` finish reason was handled by raising and
**throwing the text away**:

    if stop_reason == _TRUNCATED:
        raise LLMError("provider response hit max_tokens ...", details={...})

That is the most expensive outcome a call has — the output was generated and
billed in full — and until now the only thing recorded about it was that it
happened. Not how far it got, not which sections completed, not whether it
stopped on the second screen or the ninetieth. So "raise the stage's ceiling"
was advice with no number attached, and a reader of the failure could not tell
a request that needed 5% more room from one that needed four times as much.

**What this module is, and is firmly not.** It measures. It parses as much of
the truncated text as is syntactically complete and reports the shape of it:
which top-level keys were fully written, which one was being written when the
output stopped, and how many complete elements each list-valued key holds.

It does **not** repair, close or complete anything. There is no "add the
missing brackets and try parsing" path, deliberately: a truncated collection
that is made syntactically valid is still semantically short, and handing it on
would be exactly the "treat syntactically valid but semantically incomplete
JSON as complete" failure that the surrounding code exists to prevent. The
caller still fails. It simply now fails *informatively*, and — because
`salvage` runs on the real text and not a guess — the numbers are facts about
what was generated.

**What a caller does with it.** Three things, none of which involve accepting
the output:

* the failure's diagnostic carries `completed_items`, so the operator raising
  a ceiling knows what to raise it to, and an automated check can tell "almost
  finished" from "stopped at the start";
* the counts identify which sections are already done, which is what a
  *targeted* continuation needs — the surrounding architecture's answer to size
  is to divide the request (`app.flow.batching`,
  `app.flow.action_schema`), and this says where a division would land;
* the text itself is preserved as `LLMError.raw_output`, which
  `app.flow.capture` writes to the rejected-attempt file. `raw_output` is
  deliberately outside `details` and so never reaches a stored diagnostic —
  see `app.core.errors`.

Pure: no provider, no network, no vendor SDK, no clock. Reads a string.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "SalvagedOutput",
    "extract_complete_items",
    "extract_complete_members",
    "salvage_truncated_json",
]

#: Sentinel for "the text did not parse", so `None` stays a legal parsed value.
_UNPARSED = object()


@dataclass(frozen=True)
class SalvagedOutput:
    """How much of a truncated response was syntactically complete.

    `complete` exists and is almost always `False`: a response that parses
    whole is not truncated, and the one case where this reports `True` is a
    provider that set `MAX_TOKENS` on output that happened to end on a
    boundary. Saying so is better than assuming it cannot happen — but it is
    still **not** permission to use the output, because a complete *object* can
    hold a short *list*, which is what `completed_items` is for.
    """

    #: Whether the text parses as a whole JSON value. Never a reason to accept
    #: a truncated response; see the class docstring.
    complete: bool = False
    #: Characters the provider did produce, which is the figure a ceiling is
    #: compared against.
    text_length: int = 0
    #: How deeply nested the output was where it stopped. `0` means it had not
    #: opened a container, which is a response that produced nothing usable.
    depth_at_cut: int = 0
    #: Top-level keys whose value was fully written.
    completed_keys: tuple[str, ...] = ()
    #: The top-level key being written when the output stopped, if any. This is
    #: the section a continuation would resume inside.
    incomplete_key: str | None = None
    #: For each top-level key holding a list, how many of its elements are
    #: complete. The number that answers "how short is it?".
    completed_items: dict[str, int] = field(default_factory=dict)

    def to_metrics(self) -> dict[str, Any]:
        """Flat and JSON-safe, for a diagnostic's evidence or telemetry.

        Keys and counts only — no element of the output's content, because this
        goes into a stored `error_details` and the model's own text must not.
        """
        return {
            "salvage_complete": self.complete,
            "salvage_text_length": self.text_length,
            "salvage_depth_at_cut": self.depth_at_cut,
            "salvage_completed_keys": list(self.completed_keys),
            "salvage_incomplete_key": self.incomplete_key,
            "salvage_completed_items": dict(self.completed_items),
        }


@dataclass
class _Frame:
    """One open container while scanning, and what has completed inside it."""

    kind: str
    #: The object key this container sits under, for a container that is a
    #: value rather than the root.
    under: str | None = None
    #: Values completed directly inside it — array elements, or object members.
    completed: int = 0
    #: The key whose value is being read, for an object.
    current_key: str | None = None
    #: Keys whose values completed, for an object.
    done_keys: list[str] = field(default_factory=list)
    #: Completed element counts of containers that have *closed* inside this
    #: one, keyed by the key they sat under.
    closed_counts: dict[str, int] = field(default_factory=dict)


def _scan(text: str) -> list[_Frame]:
    """Walk `text` once and return the container stack as it stood at the end.

    A hand-written walk rather than an incremental JSON parser, because the
    standard library has none and the only thing wanted is structure. **No
    value is ever materialised**: keys are read because a report keyed by
    anything else would be unusable, and nothing else is retained, so no part
    of the model's output survives this function.

    The frames are returned *open* on purpose. The number that matters most for
    a truncated response — how many elements of the list it was in the middle
    of are finished — is only knowable from a container that has not closed,
    and a scan that reported closed containers alone said nothing at all about
    the common case.
    """
    stack: list[_Frame] = []
    #: Frames that have closed at the root, kept so a response whose root
    #: object completed is still describable.
    root: _Frame | None = None

    in_string = False
    escaped = False
    string_start = -1
    pending_key: str | None = None
    expecting_key = False

    def finish_value() -> None:
        """One value in the innermost container is complete."""
        if not stack:
            return
        frame = stack[-1]
        frame.completed += 1
        if frame.kind == "object" and frame.current_key is not None:
            frame.done_keys.append(frame.current_key)
            frame.current_key = None

    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
                if expecting_key:
                    pending_key = text[string_start:index]
                    expecting_key = False
                    if stack and stack[-1].kind == "object":
                        stack[-1].current_key = pending_key
                else:
                    finish_value()
            index += 1
            continue

        if char == '"':
            in_string = True
            string_start = index + 1
            index += 1
            continue

        if char in "{[":
            kind = "object" if char == "{" else "array"
            stack.append(_Frame(kind=kind, under=pending_key))
            pending_key = None
            expecting_key = kind == "object"
            index += 1
            continue

        if char in "}]":
            if stack:
                closed = stack.pop()
                if stack:
                    parent = stack[-1]
                    # Only an array's own element count is carried up, and
                    # only one level. A closed *object* contributes nothing
                    # countable, and namespacing its children up the stack
                    # produced entries keyed by an element's own field name —
                    # noise that reads like a finding.
                    if closed.under and closed.kind == "array":
                        parent.closed_counts[closed.under] = closed.completed
                    finish_value()
                else:
                    root = closed
                    break
            index += 1
            continue

        if char == ",":
            if stack and stack[-1].kind == "object":
                expecting_key = True
            index += 1
            continue

        if char in ": \t\r\n":
            index += 1
            continue

        # A bare literal: a number, `true`, `false` or `null`. Consume it.
        literal_start = index
        while index < length and text[index] not in ' \t\r\n,}]:"':
            index += 1
        if index == literal_start:  # pragma: no cover - an unexpected character
            index += 1
        elif index < length:
            # A delimiter follows, so the literal demonstrably ended. A literal
            # running to the *end* of the text is not countable: `4` may be the
            # start of `42` and `tr` the start of `true`, and counting it would
            # over-report — claiming output the provider had not finished, which
            # is worse than claiming none.
            finish_value()

    return [root] if root is not None and not stack else stack


def salvage_truncated_json(text: str | None) -> SalvagedOutput:
    """Measure how much of `text` is syntactically complete.

    Never raises, whatever the input: this runs while an error is already being
    assembled, and a measurement that fails must not replace the failure it was
    describing. Unparseable or empty text gives a report of zeroes, which is
    itself the honest answer — the response produced nothing usable.
    """
    content = text or ""
    if not content.strip():
        return SalvagedOutput(text_length=len(content))

    try:
        parsed = json.loads(content)
    except (ValueError, RecursionError):
        parsed = _UNPARSED
    if parsed is not _UNPARSED:
        # It parses whole. Still reported, with its own item counts, because a
        # complete object can carry a short list.
        return SalvagedOutput(
            complete=True,
            text_length=len(content),
            depth_at_cut=0,
            completed_keys=tuple(parsed) if isinstance(parsed, dict) else (),
            completed_items=(
                {key: len(value) for key, value in parsed.items() if isinstance(value, list)}
                if isinstance(parsed, dict)
                else {}
            ),
        )

    try:
        stack = _scan(content)
    except (IndexError, RecursionError, ValueError):  # pragma: no cover - see the docstring
        return SalvagedOutput(text_length=len(content))

    if not stack:
        return SalvagedOutput(text_length=len(content))

    root = stack[0]
    # Counts from every container that closed, plus the live count of every
    # container still open under a named key. The second half is the point: the
    # list the response was in the middle of is the one worth counting, and it
    # has not closed.
    items: dict[str, int] = dict(root.closed_counts)
    for frame in stack[1:]:
        items.update(frame.closed_counts)
    for frame in stack:
        if frame.kind == "array" and frame.under:
            # Still open, so `completed` is how many of its elements are
            # finished — the figure a closed container reports and an open one
            # could not, which is the whole reason the frames come back open.
            items[frame.under] = frame.completed

    # Which top-level key the output stopped inside. Taken from the root frame
    # where it has one, and otherwise from the outermost named container on the
    # stack — a response cut three objects deep is still cut inside `screens`.
    incomplete = root.current_key
    if incomplete is None:
        incomplete = next((frame.under for frame in stack[1:] if frame.under), None)

    return SalvagedOutput(
        complete=False,
        text_length=len(content),
        depth_at_cut=len(stack),
        completed_keys=tuple(root.done_keys),
        incomplete_key=incomplete,
        completed_items=items,
    )


def extract_complete_items(text: str | None, key: str) -> list[Any]:
    """The *complete* elements of top-level array `key`, as parsed values.

    What `salvage_truncated_json` measures, this one hands back — and it is the
    step that turns a preserved partial response into a continuable one. A
    truncated answer that got through six of fifteen screens holds six usable
    screens; asking for all fifteen again pays for those six twice.

    **Completeness is decided by re-parsing, not by the scan.** The walk finds
    each element's start and end offsets and `json.loads` is then run on that
    exact slice: an element survives only if it is independently valid JSON. So
    a half-written object cannot be returned with its tail guessed at, and a
    bug in the offset arithmetic produces *fewer* items rather than malformed
    ones. The caller validates each against its own contract on top of that —
    see `app.flow.continuation`, which parses every item through the stage's
    item model and treats a failure as the part's problem rather than silently
    dropping it.

    Returns `[]` for text with no such array, for an empty one, and for
    anything unparseable. Never raises: this runs while a failure is being
    handled.

    `key` is matched at the **top level only**. A nested `screens` inside an
    element is not it, and an array under a different key is not it, because a
    continuation has to know exactly which collection it is extending.
    """
    content = text or ""
    if not content.strip() or not key:
        return []

    try:
        spans = _item_spans(content, key)
    except (IndexError, RecursionError, ValueError):  # pragma: no cover - defensive
        return []

    items: list[Any] = []
    for start, end in spans:
        try:
            items.append(json.loads(content[start:end]))
        except (ValueError, RecursionError):
            # The scan believed this element closed and it does not parse. Stop
            # rather than skip: elements after a bad one cannot be trusted to be
            # the ones the caller thinks they are, and a gap in the middle of a
            # continued collection is the one thing a merge cannot detect.
            break
    return items


def _item_spans(text: str, key: str) -> list[tuple[int, int]]:
    """`(start, end)` offsets of each closed element of top-level array `key`.

    One pass, with the same string/escape handling `_scan` uses. Only elements
    of the array that sits directly under `key` in the root object are
    reported, and only those whose closing delimiter was actually written.
    """
    spans: list[tuple[int, int]] = []
    depth = 0
    in_string = False
    escaped = False
    pending_key: str | None = None
    expecting_key = False
    string_start = -1
    #: The depth at which the wanted array's elements live, once found.
    item_depth: int | None = None
    #: Where the element currently being read began.
    item_start = -1

    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
                if expecting_key:
                    pending_key = text[string_start:index]
                    expecting_key = False
                elif item_depth is not None and depth == item_depth and item_start >= 0:
                    # A bare string element of the array closed here.
                    spans.append((item_start, index + 1))
                    item_start = -1
            index += 1
            continue

        if char == '"':
            in_string = True
            string_start = index + 1
            if item_depth is not None and depth == item_depth and not expecting_key:
                item_start = index
            index += 1
            continue

        if char in "{[":
            if char == "[" and depth == 1 and pending_key == key and item_depth is None:
                # The wanted array. Its elements sit one level deeper.
                item_depth = depth + 1
            elif item_depth is not None and depth == item_depth and item_start < 0:
                item_start = index
            depth += 1
            pending_key = None
            expecting_key = char == "{"
            index += 1
            continue

        if char in "}]":
            depth -= 1
            if item_depth is not None and depth == item_depth and item_start >= 0:
                spans.append((item_start, index + 1))
                item_start = -1
            elif item_depth is not None and depth == item_depth - 1:
                # The wanted array itself closed; nothing after it is an element.
                return spans
            expecting_key = False
            index += 1
            continue

        if char == ",":
            if depth >= 1:
                expecting_key = _container_is_object(text, index)
            index += 1
            continue

        if char in ": \t\r\n":
            index += 1
            continue

        # A bare literal element: a number, `true`, `false` or `null`.
        literal_start = index
        while index < length and text[index] not in ' \t\r\n,}]:"':
            index += 1
        if index == literal_start:  # pragma: no cover - an unexpected character
            index += 1
        elif item_depth is not None and depth == item_depth and index < length:
            # Countable only because a delimiter follows, so it demonstrably
            # ended — the same rule `_scan` applies.
            spans.append((literal_start, index))
    return spans


def _container_is_object(text: str, comma: int) -> bool:
    """Whether the comma at `comma` separates members of an object.

    Scans back for the nearest unmatched `{` or `[`. Needed because
    `expecting_key` must be set after a comma inside an object and not inside
    an array, and the array's own elements may be objects.
    """
    depth = 0
    index = comma - 1
    while index >= 0:
        char = text[index]
        if char == '"':
            # Skip the string, honouring escapes, by counting preceding slashes.
            index -= 1
            while index >= 0:
                if text[index] == '"':
                    slashes = 0
                    probe = index - 1
                    while probe >= 0 and text[probe] == "\\":
                        slashes += 1
                        probe -= 1
                    if slashes % 2 == 0:
                        break
                index -= 1
            index -= 1
            continue
        if char in "}]":
            depth += 1
        elif char in "{[":
            if depth == 0:
                return char == "{"
            depth -= 1
        index -= 1
    return False


def extract_complete_members(text: str | None) -> dict[str, Any]:
    """Top-level object members whose value was fully written.

    The scalar half of `extract_complete_items`. A truncated answer that got as
    far as `{"schema_version": "1.0", "screens": [...` holds a usable
    `schema_version`, and a continuation needs it: the merged artifact has to
    satisfy the response model's *required* fields, and a field the first part
    did write should not have to be asked for again.

    Only members that closed are returned, decided the same conservative way —
    `json.loads` over the exact value slice, so a half-written value is absent
    rather than guessed. A member whose value is an array or object is included
    when it closed, which for a continuable collection it generally has not.

    Returns `{}` for anything that is not a truncated or complete JSON object,
    and never raises.
    """
    content = text or ""
    if not content.strip():
        return {}
    try:
        spans = _member_spans(content)
    except (IndexError, RecursionError, ValueError):  # pragma: no cover - defensive
        return {}
    members: dict[str, Any] = {}
    for key, start, end in spans:
        try:
            members[key] = json.loads(content[start:end])
        except (ValueError, RecursionError):
            continue
    return members


def _member_spans(text: str) -> list[tuple[str, int, int]]:
    """`(key, value_start, value_end)` for each closed member of the root object."""
    spans: list[tuple[str, int, int]] = []
    depth = 0
    in_string = False
    escaped = False
    string_start = -1
    expecting_key = False
    pending_key: str | None = None
    value_start = -1

    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
                if expecting_key:
                    pending_key = text[string_start:index]
                    expecting_key = False
                elif depth == 1 and pending_key is not None and value_start >= 0:
                    spans.append((pending_key, value_start, index + 1))
                    pending_key, value_start = None, -1
            index += 1
            continue

        if char == '"':
            in_string = True
            string_start = index + 1
            if depth == 1 and not expecting_key and pending_key is not None:
                value_start = index
            index += 1
            continue

        if char in "{[":
            if depth == 1 and pending_key is not None and value_start < 0:
                value_start = index
            depth += 1
            if depth == 1:
                expecting_key = True
            index += 1
            continue

        if char in "}]":
            depth -= 1
            if depth == 1 and pending_key is not None and value_start >= 0:
                spans.append((pending_key, value_start, index + 1))
                pending_key, value_start = None, -1
            elif depth == 0:
                return spans
            index += 1
            continue

        if char == ",":
            if depth == 1:
                expecting_key = True
                pending_key, value_start = None, -1
            index += 1
            continue

        if char in ": \t\r\n":
            index += 1
            continue

        literal_start = index
        while index < length and text[index] not in ' \t\r\n,}]:"':
            index += 1
        if index == literal_start:  # pragma: no cover - an unexpected character
            index += 1
        elif depth == 1 and pending_key is not None and index < length:
            # A delimiter follows, so the literal ended — the same rule the
            # other two walks apply, and for the same reason.
            spans.append((pending_key, literal_start, index))
            pending_key, value_start = None, -1
    return spans
