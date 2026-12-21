"""Interaction fidelity in the recorder: one user act is one observation (P0-A/B/C).

Three defects this pins, all measured on the real 219-observation capture of
`the-internet.herokuapp.com` whose shape `tests/completeness_fixtures.py`
reproduces:

* **doubled interactions.** The observer listens for `click` *and* `change`, so
  one checkbox tick arrived as two observations. The capture recorded 18 clicks
  and 18 fills on a single textbox, and 9 + 9 on one checkbox: 140 interaction
  observations for 45 distinct interactions. Every one of them is then an
  observation `app.flow.completeness` demands a citation for.
* **wrong verbs.** `change` mapped to `fill` for every control, so a checkbox
  tick read "fills in" and a dropdown choice read "fills in". Four of the seven
  verbs in `ActionVerb` -- `check`, `uncheck`, `select`, `press` -- could not be
  produced at all, and no keyboard act was observed.
* **junk targets.** A click with no interactive ancestor fell back to the raw
  event target, so a click on the page background was recorded as an
  interaction on role `html` whose accessible name was the page's inline
  JavaScript. Completeness then required the model to declare an action
  representing it.

The browser is never launched here: `_on_action` is the trusted boundary every
report crosses, so the rules are enforced and tested there. The observer script
is additionally checked as text, which is all that can be done without a
browser.
"""

import typing

import pytest

from app.ingestion.walkthrough import ActionVerb
from app.walkthrough import recorder as recorder_module
from tests.test_walkthrough_recorder import (
    DASHBOARD_PAGE,
    DASHBOARD_URL,
    FakePage,
    recorder_at,
)

# --- P0-A: one user act is one observation -------------------------------------


def test_a_checkbox_tick_records_one_interaction_not_two() -> None:
    """Click then change on the same control is one act, not two.

    The exact shape behind the 9 + 9 on `checkboxes` in the real capture.
    """
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "checkbox", "name": "Terms", "token": 7})
    recorder._on_action(
        {"action": "change", "role": "checkbox", "name": "Terms", "token": 7, "checked": True}
    )

    assert len(recorder.observations) == 1
    assert recorder.observations[0].action == "check"


def test_a_text_field_click_then_change_records_only_the_fill() -> None:
    """The 18 + 18 on the `inputs` textbox collapses to 18 fills."""
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "textbox", "name": "Email", "token": 1})
    recorder._on_action({"action": "change", "role": "textbox", "name": "Email", "token": 1})

    assert [o.action for o in recorder.observations] == ["fill"]


def test_a_click_with_no_following_change_is_still_recorded() -> None:
    """Suppression is retroactive and conservative: no change, no suppression."""
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "textbox", "name": "Email", "token": 1})
    recorder._on_action({"action": "click", "role": "button", "name": "Log in", "token": 2})

    assert [o.action for o in recorder.observations] == ["click", "click"]


def test_a_non_adjacent_change_does_not_suppress_an_earlier_click() -> None:
    """Only the immediately preceding report can be the same act."""
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "textbox", "name": "Email", "token": 1})
    recorder._on_action({"action": "click", "role": "button", "name": "Log in", "token": 2})
    recorder._on_action({"action": "change", "role": "textbox", "name": "Email", "token": 1})

    assert [o.action for o in recorder.observations] == ["click", "click", "fill"]


def test_a_click_on_a_different_control_is_not_suppressed() -> None:
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "checkbox", "name": "Terms", "token": 7})
    recorder._on_action(
        {"action": "change", "role": "checkbox", "name": "Marketing", "token": 8, "checked": True}
    )

    assert [o.action for o in recorder.observations] == ["click", "check"]


def test_suppression_without_a_token_falls_back_to_the_control_identity() -> None:
    """An older observer, and every existing test, reports no token."""
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "checkbox", "name": "Terms"})
    recorder._on_action({"action": "change", "role": "checkbox", "name": "Terms", "checked": True})

    assert [o.action for o in recorder.observations] == ["check"]


def test_suppression_keeps_observation_indexes_contiguous() -> None:
    recorder = recorder_at()
    recorder.observe_screen()
    recorder._on_action({"action": "click", "role": "checkbox", "name": "Terms", "token": 7})
    recorder._on_action(
        {"action": "change", "role": "checkbox", "name": "Terms", "token": 7, "checked": True}
    )
    recorder._on_action({"action": "click", "role": "button", "name": "Log in", "token": 2})

    assert [o.index for o in recorder.observations] == [0, 1, 2]
    assert recorder.capture().observations[-1].index == 2


def test_a_suppressed_click_never_becomes_a_navigation_trigger() -> None:
    """The surviving observation is the cause, so the edge must name it."""
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "checkbox", "name": "Terms", "token": 7})
    recorder._on_action(
        {"action": "change", "role": "checkbox", "name": "Terms", "token": 7, "checked": True}
    )
    page: FakePage = recorder._page  # type: ignore[assignment]
    page.url = DASHBOARD_URL
    page.described = DASHBOARD_PAGE
    recorder.poll()

    navigation = next(o for o in recorder.observations if o.kind == "navigation")
    surviving = next(o for o in recorder.observations if o.kind == "action")
    assert navigation.trigger_index == surviving.index
    assert surviving.action == "check"


# --- P0-B: the verb describes what the user did --------------------------------


@pytest.mark.parametrize(
    ("role", "checked", "expected"),
    [
        ("checkbox", True, "check"),
        ("checkbox", False, "uncheck"),
        ("radio", True, "check"),
        ("combobox", None, "select"),
        ("textbox", None, "fill"),
    ],
)
def test_a_change_is_mapped_to_the_verb_the_control_implies(
    role: str, checked: bool | None, expected: str
) -> None:
    recorder = recorder_at()
    payload: dict[str, object] = {"action": "change", "role": role, "name": "Field"}
    if checked is not None:
        payload["checked"] = checked
    recorder._on_action(payload)

    assert recorder.observations[0].action == expected


def test_enter_is_recorded_as_a_press() -> None:
    recorder = recorder_at()
    recorder._on_action({"action": "press", "role": "textbox", "name": "Email", "key": "Enter"})

    assert recorder.observations[0].action == "press"


def test_escape_is_recorded_as_a_press() -> None:
    recorder = recorder_at()
    recorder._on_action({"action": "press", "role": "textbox", "name": "Email", "key": "Escape"})

    assert recorder.observations[0].action == "press"


def test_a_press_followed_by_a_submit_is_one_act() -> None:
    """Enter in a field fires both; the submit is what the user meant."""
    recorder = recorder_at()
    recorder._on_action(
        {"action": "press", "role": "textbox", "name": "Email", "key": "Enter", "token": 1}
    )
    recorder._on_action({"action": "submit", "role": "form", "name": "Sign in", "token": 9})

    assert [o.action for o in recorder.observations] == ["submit"]


def test_an_escape_press_is_not_superseded_by_a_later_submit() -> None:
    """Escape dismisses; it never submits, so these are two acts."""
    recorder = recorder_at()
    recorder._on_action(
        {"action": "press", "role": "textbox", "name": "Email", "key": "Escape", "token": 1}
    )
    recorder._on_action({"action": "submit", "role": "form", "name": "Sign in", "token": 9})

    assert [o.action for o in recorder.observations] == ["press", "submit"]


def test_a_click_is_not_superseded_by_a_submit() -> None:
    """Clicking a submit button fires `click` then `submit` on different
    elements, and both are real: the button was pressed and the form went. Only
    a keystroke is folded into the submission it caused."""
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "button", "name": "Log in", "token": 1})
    recorder._on_action({"action": "submit", "role": "form", "name": "Sign in", "token": 9})

    assert [o.action for o in recorder.observations] == ["click", "submit"]


def test_every_contract_verb_is_reachable_from_the_recorder() -> None:
    """Four of seven could not be produced at all before this."""
    recorder = recorder_at()
    reports: list[dict[str, object]] = [
        {"action": "click", "role": "button", "name": "Log in", "token": 1},
        {"action": "change", "role": "textbox", "name": "Email", "token": 2},
        {"action": "change", "role": "checkbox", "name": "Terms", "token": 3, "checked": True},
        {"action": "change", "role": "checkbox", "name": "Terms", "token": 4, "checked": False},
        {"action": "change", "role": "combobox", "name": "Country", "token": 5},
        {"action": "press", "role": "textbox", "name": "Email", "key": "Escape", "token": 6},
        {"action": "submit", "role": "form", "name": "Sign in", "token": 7},
    ]
    for report in reports:
        recorder._on_action(report)

    produced = {o.action for o in recorder.observations}
    assert produced == set(typing.get_args(ActionVerb))


# --- P0-C: a junk target is not evidence ---------------------------------------
#
# Every payload below is a shape the real capture actually recorded.


def test_a_click_with_no_interactive_target_is_not_recorded() -> None:
    """`role=html`, named by the page's inline JavaScript. Observation 61."""
    recorder = recorder_at()
    recorder._on_action(
        {
            "action": "click",
            "role": "html",
            "name": "The Internet $(document).foundation();",
        }
    )

    assert recorder.observations == []


@pytest.mark.parametrize("role", ["html", "body", "div", "span", "section", "li", "element"])
def test_no_structural_role_is_recorded_as_an_interaction(role: str) -> None:
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": role, "name": "some page text"})

    assert recorder.observations == []


def test_a_click_on_a_form_is_not_an_interaction() -> None:
    """Observation 45: a click on form padding, named by every label in it."""
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "form", "name": "checkbox 1 checkbox 2"})

    assert recorder.observations == []


def test_a_form_submit_is_still_recorded() -> None:
    """The legitimate case the junk rule must not take with it. Observation 218."""
    recorder = recorder_at()
    recorder._on_action({"action": "submit", "role": "form", "name": "Retrieve password"})

    assert len(recorder.observations) == 1
    assert recorder.observations[0].action == "submit"
    assert recorder.observations[0].target.role == "form"


def test_a_rejected_junk_report_is_logged_without_its_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder = recorder_at()
    with caplog.at_level("WARNING"):
        recorder._on_action({"action": "click", "role": "html", "name": "The Internet $(document)"})

    assert caplog.records, "a discarded report must be visible"
    for record in caplog.records:
        assert "$(document)" not in record.getMessage()
        assert "The Internet" not in record.getMessage()


def test_a_tab_press_is_not_an_interaction() -> None:
    """Focus movement is not an act on the application.

    Deliberately excluded: a user tabbing through a ten-field form would add ten
    observations that completeness then requires a citation for, which is the
    burden this batch exists to reduce.
    """
    recorder = recorder_at()
    recorder._on_action({"action": "press", "role": "textbox", "name": "Email", "key": "Tab"})

    assert recorder.observations == []


# --- the injected script, read as text -----------------------------------------


def test_the_observer_listens_for_keydown() -> None:
    assert "addEventListener('keydown'" in recorder_module._OBSERVER_SCRIPT


def test_the_observer_reports_no_character_key() -> None:
    """An allowlist, so the observer can never become a keylogger.

    This is the privacy rule of `app.ingestion.walkthrough` applied to the one
    event that could carry a typed character: only named keys meaning "confirm"
    or "dismiss" are reportable, and `e.key` reaches the payload for nothing
    else.
    """
    script = recorder_module._OBSERVER_SCRIPT
    assert "REPORTABLE_KEYS" in script
    listener = script.split("addEventListener('keydown'")[1]
    assert "REPORTABLE_KEYS" in listener, "the listener filters before it reports"


def test_the_observer_does_not_fall_back_to_a_non_interactive_target() -> None:
    """The fallback that produced `role=html` is gone."""
    assert "interactive(el) || el" not in recorder_module._OBSERVER_SCRIPT


def test_the_observer_still_never_reads_a_value() -> None:
    """The privacy guard from the original suite, restated over the new script."""
    script = recorder_module._OBSERVER_SCRIPT
    assert "e.target.value" not in script
    assert "document.cookie" not in script
    assert "localStorage" not in script
    assert "sessionStorage" not in script
    assert "if ((el.tagName || '').toLowerCase() !== 'input') return '';" in script
    assert "if (['submit', 'button', 'reset'].includes(type)) return el.value || '';" in script


# --- implicit form submission ---------------------------------------------------
#
# Observed in a browser against a generic local form fixture. Pressing Enter in
# a field makes the browser submit the form, and it implements that by firing a
# synthetic `click` on the form's default submit button. The real event sequence
# is therefore four reports for one user act:
#
#     click  textbox 'Full name'   focusing the field
#     press  textbox 'Full name'   the Enter keystroke
#     click  button  'Continue'    SYNTHETIC - nobody clicked this
#     submit form    'signup'      the act
#
# The synthetic click asserts a fact that is false: the user never clicked that
# button. Left in, `app.flow.completeness` requires an action representing it,
# which is the same class of invented evidence as a click on the page
# background. Implicit submission is part of HTML, not of any one application,
# so the rule is generic.


def _implicit_submission(recorder: object) -> None:
    """The browser's own sequence, replayed exactly as observed."""
    recorder._on_action(  # type: ignore[attr-defined]
        {"action": "click", "role": "textbox", "name": "Full name", "token": 1}
    )
    recorder._on_action(  # type: ignore[attr-defined]
        {"action": "press", "role": "textbox", "name": "Full name", "key": "Enter", "token": 1}
    )
    recorder._on_action(  # type: ignore[attr-defined]
        {"action": "click", "role": "button", "name": "Continue", "token": 2}
    )
    recorder._on_action(  # type: ignore[attr-defined]
        {"action": "submit", "role": "form", "name": "signup", "token": 3}
    )


def test_implicit_submission_records_one_submit_not_four_reports() -> None:
    recorder = recorder_at()
    _implicit_submission(recorder)

    # The click that focused the field is a real act and stays; the keystroke
    # and the browser's synthetic button click are both the submission.
    assert [o.action for o in recorder.observations] == ["click", "submit"]
    assert recorder.observations[0].target.role == "textbox"
    assert recorder.observations[-1].target.role == "form"


def test_implicit_submission_keeps_indexes_contiguous() -> None:
    recorder = recorder_at()
    recorder.observe_screen()
    _implicit_submission(recorder)

    assert [o.index for o in recorder.observations] == [0, 1, 2]


def test_the_submission_is_what_a_navigation_is_attributed_to() -> None:
    """The withdrawn click must not remain the trigger of what followed."""
    recorder = recorder_at()
    _implicit_submission(recorder)
    page: FakePage = recorder._page  # type: ignore[assignment]
    page.url = DASHBOARD_URL
    page.described = DASHBOARD_PAGE
    recorder.poll()

    navigation = next(o for o in recorder.observations if o.kind == "navigation")
    submit = next(o for o in recorder.observations if o.kind == "action" and o.action == "submit")
    assert navigation.trigger_index == submit.index


def test_a_user_clicked_submit_button_is_still_two_acts() -> None:
    """Observed in the same browser run: no Enter, so nothing is synthetic.

    The user really did click the button and the form really did submit, and
    collapsing those would lose the click that every test for this button needs.
    """
    recorder = recorder_at()
    recorder._on_action({"action": "click", "role": "button", "name": "Continue", "token": 2})
    recorder._on_action({"action": "submit", "role": "form", "name": "signup", "token": 3})

    assert [o.action for o in recorder.observations] == ["click", "submit"]
    assert recorder.observations[0].target.role == "button", "the button click survives"


def test_an_escape_press_before_a_button_click_and_submit_withdraws_nothing() -> None:
    """Only Enter submits a form, so only Enter can begin an implicit one."""
    recorder = recorder_at()
    recorder._on_action(
        {"action": "press", "role": "textbox", "name": "Full name", "key": "Escape", "token": 1}
    )
    recorder._on_action({"action": "click", "role": "button", "name": "Continue", "token": 2})
    recorder._on_action({"action": "submit", "role": "form", "name": "signup", "token": 3})

    assert [o.action for o in recorder.observations] == ["press", "click", "submit"]


def test_a_click_on_a_non_button_between_enter_and_submit_withdraws_nothing() -> None:
    """The synthetic click is always on the form's default button.

    Anything else between the keystroke and the submission is a real act that
    happened to be there, and must not be swallowed.
    """
    recorder = recorder_at()
    recorder._on_action(
        {"action": "press", "role": "textbox", "name": "Full name", "key": "Enter", "token": 1}
    )
    recorder._on_action({"action": "click", "role": "link", "name": "Help", "token": 4})
    recorder._on_action({"action": "submit", "role": "form", "name": "signup", "token": 3})

    assert [o.action for o in recorder.observations] == ["press", "click", "submit"]
