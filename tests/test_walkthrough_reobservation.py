"""Post-interaction screen re-observation (F2, Task 2).

Screens were described on load and after navigation only, so everything an
application does *without* moving — revealing a control, opening a dialog,
reporting a validation error, swapping a client-rendered view — was never
recorded, and a flow reconstructed from such an application could not mention
it.

An interaction now asks for a second look, and the second look records
something only if the screen actually changed. The rule is the same for every
application: digest everything a screen observation reports and compare it with
what that screen last looked like. There is no notion of which *kind* of change
matters, because that would be a judgement about one application.

Three properties this has to keep:

* **unchanged means nothing recorded** — clicking a button that does nothing
  visible is not a new screen;
* **bounded** — a page whose text moves on its own would otherwise be described
  again after every interaction for the length of the recording;
* **deterministic** — the same sequence of states always produces the same
  observations, because the digest is a pure function of what was described.

Driven through the fake page, as the rest of the recorder suite is. The live
browser counterpart is in the project's smoke verification, which exercised
revealed controls, a modal, a validation error, an SPA view swap and two
no-change interactions against a generic local fixture.
"""

from typing import Any

import pytest

from app.walkthrough.recorder import MAX_RESCREENS_PER_SCREEN, Recorder
from tests.test_walkthrough_recorder import LOGIN_URL, FakePage

BASE: dict[str, Any] = {
    "title": "A screen",
    "headings": ["Heading"],
    "controls": [{"role": "button", "name": "Reveal", "input_type": None, "required": None}],
    "links": [],
    "text": "Some text.",
}


def described(**changes: Any) -> dict[str, Any]:
    """The base screen with something about it changed."""
    return {**BASE, **changes}


def with_control(name: str) -> dict[str, Any]:
    return described(
        controls=[
            *BASE["controls"],
            {"role": "textbox", "name": name, "input_type": "text", "required": None},
        ]
    )


def recorder_on(page_state: dict[str, Any]) -> tuple[Recorder, FakePage]:
    """A recorder whose first screen is already described, as `start` leaves it."""
    recorder = Recorder(start_url=LOGIN_URL)
    page = FakePage(LOGIN_URL, page_state)
    recorder._page = page  # type: ignore[assignment]
    recorder._last_url = LOGIN_URL
    recorder.observe_screen()
    return recorder, page


def interact(recorder: Recorder, name: str = "Reveal") -> None:
    recorder._on_action({"action": "click", "role": "button", "name": name, "token": 1})


def screens(recorder: Recorder) -> list[Any]:
    return [o for o in recorder.observations if o.kind == "screen"]


# --- a change is recorded ------------------------------------------------------


def test_a_revealed_control_is_recorded_without_a_navigation() -> None:
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.described = with_control("Access code")
    recorder.poll()

    assert len(screens(recorder)) == 2
    assert [c.name for c in screens(recorder)[-1].controls] == ["Reveal", "Access code"]
    assert not [o for o in recorder.observations if o.kind == "navigation"]


def test_a_dialog_appearing_is_recorded() -> None:
    """A modal is a heading and some controls arriving; nothing special is needed."""
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.described = described(
        headings=["Heading", "Confirm something"],
        controls=[
            *BASE["controls"],
            {"role": "button", "name": "Confirm", "input_type": None, "required": None},
        ],
    )
    recorder.poll()

    assert len(screens(recorder)) == 2
    assert "Confirm something" in screens(recorder)[-1].headings


def test_a_validation_message_is_recorded_even_with_no_new_control() -> None:
    """Text alone is a state change, which is why the digest includes it."""
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.described = described(text="Some text. Amount must be a number")
    recorder.poll()

    assert len(screens(recorder)) == 2
    assert "must be a number" in (screens(recorder)[-1].text or "")


def test_a_client_rendered_view_swap_is_recorded() -> None:
    recorder, page = recorder_on(with_control("Act in A"))
    interact(recorder)
    page.described = with_control("Act in B")
    recorder.poll()

    assert len(screens(recorder)) == 2
    assert [c.name for c in screens(recorder)[-1].controls] == ["Reveal", "Act in B"]


def test_a_change_back_is_recorded_too() -> None:
    """Closing the dialog is as much a state change as opening it."""
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.described = with_control("Access code")
    recorder.poll()
    interact(recorder)
    page.described = BASE
    recorder.poll()

    assert len(screens(recorder)) == 3
    assert [c.name for c in screens(recorder)[-1].controls] == ["Reveal"]


# --- no change means nothing recorded ------------------------------------------


def test_an_interaction_that_changes_nothing_records_no_screen() -> None:
    recorder, _page = recorder_on(BASE)
    interact(recorder, "Does nothing")
    recorder.poll()

    assert len(screens(recorder)) == 1, "the first description, and no second"
    assert [o.kind for o in recorder.observations] == ["screen", "action"]


def test_repeated_no_change_interactions_record_nothing_repeatedly() -> None:
    recorder, _page = recorder_on(BASE)
    for _ in range(8):
        interact(recorder, "Does nothing")
        recorder.poll()

    assert len(screens(recorder)) == 1
    assert sum(1 for o in recorder.observations if o.kind == "action") == 8, (
        "every interaction is still recorded"
    )


def test_polling_without_an_interaction_records_nothing() -> None:
    """A re-look is asked for by an interaction, not by the clock."""
    recorder, page = recorder_on(BASE)
    page.described = with_control("Appeared on its own")
    recorder.poll()
    recorder.poll()

    assert len(screens(recorder)) == 1


# --- bounded -------------------------------------------------------------------


def test_re_observation_is_bounded_per_screen() -> None:
    """A page that changes on every interaction cannot grow without limit."""
    recorder, page = recorder_on(BASE)
    for index in range(MAX_RESCREENS_PER_SCREEN + 10):
        interact(recorder)
        page.described = described(text=f"changing text {index}")
        recorder.poll()

    assert len(screens(recorder)) == MAX_RESCREENS_PER_SCREEN + 1, (
        "the first description plus the bound"
    )


def test_interactions_keep_being_recorded_after_the_bound() -> None:
    """Only the re-description stops; the evidence of what the user did does not."""
    recorder, page = recorder_on(BASE)
    total = MAX_RESCREENS_PER_SCREEN + 6
    for index in range(total):
        interact(recorder)
        page.described = described(text=f"changing {index}")
        recorder.poll()

    assert sum(1 for o in recorder.observations if o.kind == "action") == total


def test_the_bound_is_per_screen_not_per_recording() -> None:
    recorder, page = recorder_on(BASE)
    for index in range(MAX_RESCREENS_PER_SCREEN + 4):
        interact(recorder)
        page.described = described(text=f"first screen {index}")
        recorder.poll()
    exhausted = len(screens(recorder))

    # Navigate to another screen: it gets its own allowance.
    page.url = "https://shop.test/other"
    page.described = described(title="Another screen")
    recorder.poll()
    interact(recorder)
    page.described = described(title="Another screen", text="now changed")
    recorder.poll()

    assert len(screens(recorder)) == exhausted + 2, "a new screen, then its re-look"


# --- navigation still wins -----------------------------------------------------


def test_a_navigation_is_described_unconditionally() -> None:
    """A new screen is a new screen, even if it looks like the last one."""
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.url = "https://shop.test/identical"
    page.described = BASE
    recorder.poll()

    kinds = [o.kind for o in recorder.observations]
    assert kinds == ["screen", "action", "navigation", "screen"]


def test_a_navigation_cancels_a_pending_re_look() -> None:
    """The screen a pending re-look referred to is gone, so it is not taken."""
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.url = "https://shop.test/next"
    page.described = described(title="Next")
    recorder.poll()

    assert [o.kind for o in recorder.observations] == [
        "screen",
        "action",
        "navigation",
        "screen",
    ], "one screen for the navigation, not two"


# --- invariants ----------------------------------------------------------------


def test_observation_indexes_stay_contiguous() -> None:
    recorder, page = recorder_on(BASE)
    for index in range(5):
        interact(recorder)
        page.described = described(text=f"state {index}")
        recorder.poll()

    assert [o.index for o in recorder.observations] == list(range(len(recorder.observations)))
    assert recorder.capture().observations[-1].index == len(recorder.observations) - 1


def test_re_observation_is_deterministic() -> None:
    """The same sequence of states always yields the same observations."""

    def run() -> list[str]:
        recorder, page = recorder_on(BASE)
        for state in (with_control("A"), with_control("A"), with_control("B"), BASE):
            interact(recorder)
            page.described = state
            recorder.poll()
        return [
            f"{o.kind}:{getattr(o, 'action', '')}:{len(getattr(o, 'controls', []) or [])}"
            for o in recorder.observations
        ]

    assert run() == run()


def test_a_re_observed_screen_still_carries_no_secret() -> None:
    """The digest is internal; nothing new reaches an observation."""
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.described = described(text="Some text.", title="A screen")
    page.described = with_control("Access code")
    recorder.poll()

    body = recorder.capture().model_dump_json()
    for leak in ("cookie", "localStorage", "sessionStorage", '"value"'):
        assert leak not in body


def test_the_digest_is_not_persisted() -> None:
    """It exists to compare states, and has no place in the record."""
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.described = with_control("Access code")
    recorder.poll()

    observation = screens(recorder)[-1]
    assert not hasattr(observation, "state_digest")
    assert "digest" not in recorder.capture().model_dump_json()


@pytest.mark.parametrize(
    "change",
    [
        {"title": "Changed"},
        {"headings": ["Different"]},
        {"text": "Different text."},
        {"links": [{"name": "A link", "href": "/x"}]},
    ],
    ids=["title", "headings", "text", "links"],
)
def test_any_part_of_the_described_state_counts_as_a_change(change: dict[str, Any]) -> None:
    """Nothing is interpreted: every reported part of the state is the state."""
    recorder, page = recorder_on(BASE)
    interact(recorder)
    page.described = described(**change)
    recorder.poll()

    assert len(screens(recorder)) == 2, change


def test_one_observation_is_still_one_segment() -> None:
    """The invariant every capture rests on, over a re-observed recording."""
    import json
    import uuid

    from app.core.ids import make_segment_id
    from app.ingestion.base import RawInput
    from app.ingestion.registry import default_registry
    from app.ingestion.segmentation import segment_document

    recorder, page = recorder_on(BASE)
    for index in range(4):
        interact(recorder)
        page.described = described(text=f"state {index}")
        recorder.poll()

    capture = recorder.capture()
    raw = RawInput(
        name="reobserved.walkthrough.json",
        content=json.dumps(capture.model_dump(mode="json")).encode("utf-8"),
    )
    document = default_registry().select(raw).normalize(raw)
    drafts = segment_document(document)

    assert len(capture.observations) == len(document.blocks) == len(drafts)
    assert [d.ordinal for d in drafts] == list(range(len(drafts)))
    assert all(make_segment_id(uuid.UUID(int=1), d.ordinal).startswith("seg_") for d in drafts)
