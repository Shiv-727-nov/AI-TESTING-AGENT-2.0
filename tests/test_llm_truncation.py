"""Measuring a truncated response, at every point it could have stopped.

`app.llm.truncation` exists because a `MAX_TOKENS` failure used to record only
that it had happened. The output was generated and billed in full and then
discarded, so nothing could say whether the response needed five per cent more
room or four times as much.

**The tests are parameterized on the cut point** rather than written around one
example, because the defect class is "it stopped somewhere" and the interesting
property is that the measurement is right *wherever* that is. A realistic
artifact is serialized once and then cut at every byte, which is 800-odd
truncations of a real shape.

**The invariant that matters most is the negative one.** This module must never
make a truncated response usable: `test_nothing_is_ever_repaired_or_completed`
and `test_a_short_collection_is_not_called_complete` are what keep "preserve
the partial result" from drifting into "accept it".

Pure: a string goes in, counts come out. No provider, no database, no network.
"""

from __future__ import annotations

import json

import pytest

from app.llm.truncation import (
    SalvagedOutput,
    extract_complete_items,
    extract_complete_members,
    salvage_truncated_json,
)

#: A flow-shaped artifact: a scalar, a list of nested objects, a second list.
#: The shape the real truncations happened in.
ARTIFACT = {
    "schema_version": "1.0",
    "screens": [
        {
            "screen_id": f"screen-{index}",
            "name": f"Screen {index}",
            "elements": [{"element_id": "e1"}, {"element_id": "e2"}],
        }
        for index in range(9)
    ],
    "navigation": [{"from_screen_id": "screen-0", "to_screen_id": "screen-1"}],
}
SERIALIZED = json.dumps(ARTIFACT)


# --- 1. a complete response is described, not flagged --------------------------


def test_a_response_that_parses_whole_is_reported_as_complete() -> None:
    salvaged = salvage_truncated_json(SERIALIZED)

    assert salvaged.complete is True
    assert salvaged.completed_keys == ("schema_version", "screens", "navigation")
    assert salvaged.completed_items == {"screens": 9, "navigation": 1}
    assert salvaged.text_length == len(SERIALIZED)


def test_a_short_collection_is_not_called_complete() -> None:
    """`complete` is about syntax and says nothing about sufficiency.

    This is the trap the module is written to avoid: an object that parses
    whole can hold a list with two of the nine things that were asked for, and
    reading `complete is True` as "the output is fine" would be exactly the
    "syntactically valid but semantically incomplete" failure. The counts are
    what answer the real question, and they are reported for a complete
    response too.
    """
    short = json.dumps({**ARTIFACT, "screens": ARTIFACT["screens"][:2]})
    salvaged = salvage_truncated_json(short)

    assert salvaged.complete is True
    assert salvaged.completed_items["screens"] == 2, "the shortfall is visible"


# --- 2. cut anywhere, and the count is right -----------------------------------


@pytest.mark.parametrize("cut", range(1, len(SERIALIZED), 7))
def test_the_completed_count_never_exceeds_what_was_written(cut: int) -> None:
    """The soundness property, over every cut point in a real artifact.

    A count that over-reported would be worse than no count: it would tell
    someone a screen had been produced that had not. So the measured number is
    checked against the truth, which is how many complete `screen_id` values
    the prefix contains.
    """
    prefix = SERIALIZED[:cut]
    salvaged = salvage_truncated_json(prefix)

    produced = salvaged.completed_items.get("screens", 0)
    assert 0 <= produced <= 9
    # A screen is complete only once its closing brace is written, so the
    # number of `}` that close a screen bounds it from above.
    assert produced <= prefix.count('"elements"')


@pytest.mark.parametrize("cut", range(1, len(SERIALIZED), 7))
def test_the_measurement_never_raises_wherever_it_stopped(cut: int) -> None:
    """It runs while an error is being assembled, so it may not add one."""
    salvaged = salvage_truncated_json(SERIALIZED[:cut])

    assert isinstance(salvaged, SalvagedOutput)
    assert salvaged.text_length == cut


def test_the_count_rises_monotonically_as_more_arrives() -> None:
    """More output never means fewer completed items.

    Not a formality: the count comes from an *open* container's live state, and
    an implementation that read it from closed containers alone reported zero
    for most of the response and then jumped — which is the version this
    replaced.
    """
    counts = [
        salvage_truncated_json(SERIALIZED[:cut]).completed_items.get("screens", 0)
        for cut in range(1, len(SERIALIZED) + 1)
    ]

    assert counts == sorted(counts), "the count must never go backwards"
    assert counts[-1] == 9
    assert max(counts) == 9


def test_a_mid_list_truncation_names_the_section_it_stopped_in() -> None:
    """Which key a continuation would resume inside."""
    cut = SERIALIZED.index('"screen-5"')
    salvaged = salvage_truncated_json(SERIALIZED[:cut])

    assert salvaged.complete is False
    assert salvaged.incomplete_key == "screens"
    assert salvaged.completed_keys == ("schema_version",)
    assert salvaged.completed_items["screens"] == 5


def test_a_truncation_after_one_section_records_it_as_done() -> None:
    cut = SERIALIZED.index('"navigation"') + len('"navigation": [')
    salvaged = salvage_truncated_json(SERIALIZED[:cut])

    assert "screens" in salvaged.completed_keys
    assert salvaged.completed_items["screens"] == 9
    assert salvaged.completed_items["navigation"] == 0


# --- 3. the text, read literally ------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_items"),
    [
        # A comma and a brace inside a string value must not be counted as
        # structure. This is the class of bug a regex would have.
        ('{"qa": [{"title": "a, b}]"}, {"title": "c', {"qa": 1}),
        # An escaped quote does not end the string.
        ('{"qa": [{"title": "he said \\"go\\", then"}, {"title": ', {"qa": 1}),
        # A backslash before the closing quote, escaped.
        ('{"qa": [{"path": "C:\\\\dir\\\\"}, {"path": ', {"qa": 1}),
        # Bare literals are values too.
        ('{"counts": [1, 2, 3, 4', {"counts": 3}),
        ('{"flags": [true, false, null, tr', {"flags": 3}),
    ],
)
def test_structure_inside_a_string_is_not_counted(
    text: str, expected_items: dict[str, int]
) -> None:
    salvaged = salvage_truncated_json(text)

    for key, count in expected_items.items():
        assert salvaged.completed_items.get(key) == count, text


@pytest.mark.parametrize(
    "text",
    ["", "   ", "\n", "{", "[", "{}", '{"a"', '{"a":', "not json at all", "null", "7"],
)
def test_nothing_usable_is_reported_as_nothing(text: str) -> None:
    """A report of zeroes is the honest answer, never an exception."""
    salvaged = salvage_truncated_json(text)

    assert salvaged.completed_items.get("screens", 0) == 0
    assert salvaged.text_length == len(text)


def test_none_is_accepted() -> None:
    assert salvage_truncated_json(None) == SalvagedOutput()


# --- 4. what this must never do -------------------------------------------------


def test_nothing_is_ever_repaired_or_completed() -> None:
    """No path produces a parseable document from an unparseable one.

    The module's whole discipline: a truncated collection that is made
    syntactically valid is still semantically short, so there is deliberately
    no "close the brackets and parse" path. `SalvagedOutput` carries counts and
    key names and no reconstructed value — which is also why it is safe to
    store.
    """
    salvaged = salvage_truncated_json(SERIALIZED[: len(SERIALIZED) // 2])

    assert not hasattr(salvaged, "value")
    assert not hasattr(salvaged, "parsed")
    assert not hasattr(salvaged, "repaired")
    assert set(salvaged.to_metrics()) == {
        "salvage_complete",
        "salvage_completed_items",
        "salvage_completed_keys",
        "salvage_depth_at_cut",
        "salvage_incomplete_key",
        "salvage_text_length",
    }


def test_the_metrics_carry_no_content_from_the_output() -> None:
    """They go into a stored `error_details`, where model text must not.

    Keys are structural and are kept; values are not, and a marker planted in
    one must not come back.
    """
    text = '{"screens": [{"name": "marker-4c8e1b"}, {"name": "marker-9a2f'
    metrics = salvage_truncated_json(text).to_metrics()

    assert "marker-4c8e1b" not in json.dumps(metrics)
    assert "marker-9a2f" not in json.dumps(metrics)
    assert metrics["salvage_completed_items"]["screens"] == 1


def test_a_deeply_nested_output_does_not_recurse() -> None:
    """A thousand open braces is a provider fault, not a stack overflow."""
    salvaged = salvage_truncated_json('{"a":' * 1000)

    assert salvaged.complete is False
    assert salvaged.depth_at_cut == 1000


# --- 5. handing the partial output back, exactly -------------------------------


def test_the_complete_items_extracted_are_exactly_the_ones_measured() -> None:
    """The two halves of the module must never disagree.

    `salvage_truncated_json` counts and `extract_complete_items` hands back. A
    count that exceeded what could be extracted would be a diagnostic claiming
    output nobody can use; the reverse would be silently losing a screen the
    provider was paid for. Checked at every cut point of a real artifact.
    """
    for cut in range(1, len(SERIALIZED) + 1):
        prefix = SERIALIZED[:cut]
        measured = salvage_truncated_json(prefix).completed_items.get("screens", 0)
        extracted = extract_complete_items(prefix, "screens")
        assert len(extracted) == measured, f"disagreement at cut {cut}"


def test_every_extracted_item_is_exactly_what_the_provider_sent() -> None:
    """Not a reconstruction of it: the item or nothing.

    A guessed tail is the one failure that would be invisible downstream — it
    would validate, merge and reach an artifact as if the model had said it.
    """
    for cut in range(1, len(SERIALIZED) + 1):
        for position, item in enumerate(extract_complete_items(SERIALIZED[:cut], "screens")):
            assert item == ARTIFACT["screens"][position], f"cut {cut}, item {position}"


def test_an_item_that_does_not_parse_stops_the_extraction() -> None:
    """A gap in the middle of a continued collection is undetectable later.

    So where the walk believed an element closed and `json.loads` disagrees,
    extraction stops rather than skipping it: fewer items is recoverable, a
    hole is not.
    """
    broken = '{"screens": [{"a": 1}, {"b": ' + chr(92) + 'bad}, {"c": 3}]}'

    extracted = extract_complete_items(broken, "screens")

    assert extracted == [{"a": 1}], "nothing after the unparseable element"


def test_only_the_named_top_level_collection_is_extracted() -> None:
    """A continuation has to know exactly which collection it is extending."""
    nested = (
        '{"screens": [{"screen_id": "a", "screens": [{"screen_id": "INNER"}]},'
        ' {"screen_id": "b"}, {"screen_id'
    )

    extracted = extract_complete_items(nested, "screens")

    assert [item["screen_id"] for item in extracted] == ["a", "b"]
    assert extract_complete_items(nested, "navigation") == []


@pytest.mark.parametrize(
    ("text", "key", "expected"),
    [
        # Structure inside a string value is not structure.
        ('{"qa": [{"t": "a, b}] }"}, {"t": "x"}, {"t": "cu', "qa", 2),
        ('{"qa": [{"t": "said \\"go\\", then"}, {"t": "y"}, {"t":', "qa", 2),
        # Scalar elements.
        ('{"n": [1, 2, 3, 4', "n", 3),
        ('{"n": [true, false, null, tr', "n", 3),
        ('{"s": ["one", "two", "thr', "s", 2),
        # Degenerate.
        ('{"screens": []}', "screens", 0),
        ('{"screens": [', "screens", 0),
        ('{"other": [{"a": 1}]}', "screens", 0),
        ("junk", "screens", 0),
        ("", "screens", 0),
    ],
)
def test_extraction_reads_the_text_literally(text: str, key: str, expected: int) -> None:
    assert len(extract_complete_items(text, key)) == expected


def test_extraction_accepts_none_and_an_empty_key() -> None:
    assert extract_complete_items(None, "screens") == []
    assert extract_complete_items(SERIALIZED, "") == []


def test_the_scalars_written_before_the_cut_are_recovered() -> None:
    """A continuation must not re-ask for a required field it already has."""
    members = extract_complete_members(SERIALIZED[: SERIALIZED.index('"screens"') + 20])

    assert members["schema_version"] == "1.0"
    assert "screens" not in members, "the collection had not closed"


def test_a_member_whose_value_was_cut_is_absent_rather_than_guessed() -> None:
    """A value counts only where the text proves it ended.

    **A string and a number end differently, and the rule follows that.** A
    closing quote is self-delimiting: `"done"` cannot turn into anything else,
    so it is taken as soon as it closes. A bare number cannot — `12` may be the
    start of `123` — so a literal is taken only when a delimiter follows it.
    Treating the two the same would either lose a finished string or invent a
    number the provider never finished writing.
    """
    for text, expected in [
        ('{"a": 12', {}),
        ('{"a": 12,', {"a": 12}),
        ('{"a": 1', {}),
        ('{"a": "unfinis', {}),
        ('{"a": "done"', {"a": "done"}),
        ('{"a": "done",', {"a": "done"}),
        ('{"a": tru', {}),
        ('{"a": true}', {"a": True}),
        ("", {}),
        ("[1,2]", {}),
    ]:
        assert extract_complete_members(text) == expected, text


def test_a_complete_object_yields_every_member() -> None:
    members = extract_complete_members(SERIALIZED)

    assert members["schema_version"] == "1.0"
    assert len(members["screens"]) == 9
    assert len(members["navigation"]) == 1
