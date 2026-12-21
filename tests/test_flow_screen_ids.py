"""Walkthrough screen-id normalisation: what it rescues, and what it must not touch.

**The run this module exists for.** A Toolshop walkthrough (project `c4b811b4`,
run `e115c644`, `flow_reconstruction_stage1`, prompt version 9) returned eight
screens, four of whose ids were URL routes::

    product/01m5ma4df9tq943phdsdqt5qwy
    product/01m5ma4dfvhvxsx9t18sd85mbw
    product/01m5ma4djmfx8s5ag2fjrex7sp
    auth/login

`Identifier` is `^[A-Za-z0-9][A-Za-z0-9_.:\\-]*$`, so the whole response was
refused. It was **not** truncated — `stop_reason: STOP`, 20,080 output tokens of
a 32,000 ceiling — so a complete, substantively correct answer was lost to four
characters. A walkthrough's evidence *is* a list of visited URLs, which is why
this is the one pipeline where route-shaped ids are the natural answer.

The tests are grouped by the thing most likely to go wrong:

1. the rewrite rules, including the one that already bit (a valid id rewritten);
2. references staying consistent with declarations;
3. everything that must be left alone;
4. the guard being walkthrough-only, with the document and transcript paths
   proven to still refuse what they refused before.

Offline throughout: no provider, no browser, no database beyond the fixtures.
"""

import re
from typing import Any

import pytest
from pydantic import ValidationError

from app.flow.document import DocumentBatchDraft
from app.flow.screen_ids import (
    MAX_SCREEN_ID_LENGTH,
    SCREEN_ID_FALLBACK,
    is_valid_screen_id,
    normalize_screen_id,
    normalize_walkthrough_screen_ids,
)
from app.flow.staged import FlowDraft, WalkthroughFlowDraft
from app.schemas.common import Identifier

#: The four ids the live run was refused for, verbatim from the debug capture.
TOOLSHOP_INVALID = (
    "product/01m5ma4df9tq943phdsdqt5qwy",
    "product/01m5ma4dfvhvxsx9t18sd85mbw",
    "product/01m5ma4djmfx8s5ag2fjrex7sp",
    "auth/login",
)

#: And the four it accepted, which must come back unchanged.
TOOLSHOP_VALID = ("home", "checkout", "rentals", "contact")


def ref(segment_id: str = "seg_aaaaaa_0001") -> dict[str, str]:
    return {"segment_id": segment_id, "confidence": "explicit"}


def screen(screen_id: Any, **extra: Any) -> dict[str, Any]:
    return {
        "screen_id": screen_id,
        "name": "A screen",
        "source_refs": [ref()],
        **extra,
    }


def draft(*screen_ids: Any, entry: str | None = None, **extra: Any) -> dict[str, Any]:
    return {
        "name": "Walkthrough",
        "entry_screen_id": entry,
        "screens": [screen(sid) for sid in screen_ids],
        "source_refs": [ref()],
        **extra,
    }


# --- 1. the rewrite rules -------------------------------------------------------


def test_the_pattern_this_module_enforces_is_the_contracts_own() -> None:
    """Read off `Identifier` rather than trusted as a copy.

    `app.flow.screen_ids` keeps its own compiled pattern so validity can be
    decided before Pydantic runs. This is what stops the copy drifting from the
    contract it is supposed to mirror.
    """
    constraint = next(meta for meta in Identifier.__metadata__ if getattr(meta, "pattern", None))
    assert constraint.pattern == r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$"
    assert constraint.max_length == MAX_SCREEN_ID_LENGTH

    compiled = re.compile(constraint.pattern)
    for value in (*TOOLSHOP_VALID, "a.b:c-d", "dynamic_loading--id", "X9"):
        assert is_valid_screen_id(value) is bool(compiled.match(value))


@pytest.mark.parametrize(
    "value,expected",
    [
        ("product/01m5ma4df9tq943phdsdqt5qwy", "product-01m5ma4df9tq943phdsdqt5qwy"),
        ("auth/login", "auth-login"),
        ("a/b/c", "a-b-c"),
        ("spaced id", "spaced-id"),
        ("  padded  ", "padded"),
        ("/leading-slash", "leading-slash"),
        (".leading-dot", "leading-dot"),
        ("trailing/", "trailing"),
        ("a//b", "a-b"),
        ("a/ /b", "a-b"),
        ("checkout?step=1", "checkout-step-1"),
        ("", SCREEN_ID_FALLBACK),
        ("///", SCREEN_ID_FALLBACK),
        ("   ", SCREEN_ID_FALLBACK),
        (None, SCREEN_ID_FALLBACK),
    ],
)
def test_an_invalid_id_becomes_the_nearest_legal_one(value: Any, expected: str) -> None:
    """Deterministic, and it keeps the route's information.

    `auth/login` becomes `auth-login`, not `screen-7`: the point is to admit the
    answer the model gave, not to replace it with a label.
    """
    assert normalize_screen_id(value) == expected
    assert is_valid_screen_id(normalize_screen_id(value))


@pytest.mark.parametrize(
    "value",
    [*TOOLSHOP_VALID, "a.b:c-d", "dynamic_loading--id", "A1", "x" * MAX_SCREEN_ID_LENGTH],
)
def test_an_already_valid_id_is_returned_byte_identical(value: str) -> None:
    """**The regression this rule was added for.**

    An earlier version collapsed runs of separators unconditionally, so
    `dynamic_loading--id` - which `Identifier` accepts - became
    `dynamic_loading-id`. The declaration was renamed and stage 2's navigation
    still referred to the original, so normalisation broke the very references
    it exists to keep consistent. A valid id is now short-circuited before any
    rewriting happens.
    """
    assert normalize_screen_id(value) == value


def test_normalisation_is_idempotent() -> None:
    """Running it twice is running it once, so it is safe to apply to everything."""
    for value in (*TOOLSHOP_INVALID, "a//b", "", "  x  "):
        once = normalize_screen_id(value)
        assert normalize_screen_id(once) == once


def test_an_over_long_id_is_cut_to_the_contracts_bound() -> None:
    """And not left ending on a separator, which would fail the pattern anyway."""
    long = "product/" + "a" * 200
    result = normalize_screen_id(long)
    assert len(result) == MAX_SCREEN_ID_LENGTH
    assert is_valid_screen_id(result)


# --- 2. uniqueness and references ----------------------------------------------


def test_two_routes_normalising_to_the_same_id_are_made_unique() -> None:
    """Collisions are real: `a/b` and `a-b` are one string after rewriting."""
    payload, renames = normalize_walkthrough_screen_ids(draft("a/b", "a-b", "a.b"))
    ids = [s["screen_id"] for s in payload["screens"]]

    assert len(ids) == len(set(ids)), ids
    assert all(is_valid_screen_id(i) for i in ids)
    # The already-valid ones keep their names; the route yields.
    assert "a-b" in ids and "a.b" in ids
    assert renames == {"a/b": "a-b-2"}


def test_a_rescued_id_never_takes_a_valid_screens_name() -> None:
    """Valid ids are reserved first, so an unchanged screen is never renamed.

    The stronger claim wins: an id the contract already accepts may be the
    target of references this module cannot see.
    """
    payload, renames = normalize_walkthrough_screen_ids(draft("auth-login", "auth/login"))
    ids = [s["screen_id"] for s in payload["screens"]]

    assert ids[0] == "auth-login", "the valid one is untouched"
    assert ids[1] == "auth-login-2"
    assert renames == {"auth/login": "auth-login-2"}


def test_every_reference_to_a_renamed_screen_is_rewritten() -> None:
    """Declarations and references move together or the draft is worse than before."""
    payload = draft("home", "auth/login", entry="auth/login")
    payload["navigation"] = [
        {"from_screen_id": "home", "to_screen_id": "auth/login", "source_refs": [ref()]},
        {"from_screen_id": "auth/login", "to_screen_id": "home", "source_refs": [ref()]},
    ]
    normalized, renames = normalize_walkthrough_screen_ids(payload)

    assert renames == {"auth/login": "auth-login"}
    assert normalized["entry_screen_id"] == "auth-login"
    assert [e["from_screen_id"] for e in normalized["navigation"]] == ["home", "auth-login"]
    assert [e["to_screen_id"] for e in normalized["navigation"]] == ["auth-login", "home"]


def test_a_reference_to_something_never_declared_is_left_alone() -> None:
    """A genuinely dangling reference stays dangling, and stays reportable.

    Renaming it through a near-match would turn a detectable error into a wrong
    answer - the one outcome worse than the failure being fixed.
    """
    payload = draft("home", "auth/login", entry="nowhere/at-all")
    normalized, _ = normalize_walkthrough_screen_ids(payload)
    assert normalized["entry_screen_id"] == "nowhere/at-all"


def test_a_draft_needing_nothing_is_returned_unchanged() -> None:
    """The expected case costs one walk and reports no renames."""
    payload = draft(*TOOLSHOP_VALID, entry="home")
    normalized, renames = normalize_walkthrough_screen_ids(payload)
    assert renames == {}
    assert normalized is payload


def test_the_input_payload_is_not_mutated() -> None:
    """A failed normalisation must not leave a half-rewritten draft behind."""
    payload = draft("home", "auth/login", entry="auth/login")
    before = payload["screens"][1]["screen_id"]
    normalize_walkthrough_screen_ids(payload)
    assert payload["screens"][1]["screen_id"] == before
    assert payload["entry_screen_id"] == "auth/login"


# --- 3. what must be left alone -------------------------------------------------


def test_urls_routes_selectors_and_values_keep_their_slashes() -> None:
    """**A string is rewritten for its role, never for its characters.**

    Everything here contains a slash or a space and none of it is an identifier,
    so none of it may change - including a `url` whose value is exactly the
    route a screen id was derived from.
    """
    payload = draft("auth/login", entry="auth/login")
    payload["description"] = "Covers /auth/login and /product/:id"
    payload["screens"][0]["description"] = "Served at https://toolshop.test/auth/login"
    payload["screens"][0]["elements"] = [
        {
            "element_id": "email",
            "label": "E-mail / username",
            "element_type": "text_input",
            "source_refs": [ref("seg_c4b811_0007")],
            "validations": [{"description": "Must contain / and @", "source_refs": [ref()]}],
        }
    ]
    payload["screens"][0]["actions"] = [
        {
            "action_id": "submit",
            "description": "Clicks 'Log in' at /auth/login",
            "element_id": "email",
            "outcome": "Navigates to /account",
            "source_refs": [ref("seg_c4b811_0008")],
        }
    ]
    normalized, renames = normalize_walkthrough_screen_ids(payload)

    assert renames == {"auth/login": "auth-login"}
    screen_payload = normalized["screens"][0]
    assert normalized["description"] == "Covers /auth/login and /product/:id"
    assert screen_payload["description"] == "Served at https://toolshop.test/auth/login"
    assert screen_payload["elements"][0]["label"] == "E-mail / username"
    assert screen_payload["elements"][0]["validations"][0]["description"] == (
        "Must contain / and @"
    )
    assert screen_payload["actions"][0]["description"] == "Clicks 'Log in' at /auth/login"
    assert screen_payload["actions"][0]["outcome"] == "Navigates to /account"
    # Identifiers that are not screen ids, and every citation, are untouched.
    assert screen_payload["elements"][0]["element_id"] == "email"
    assert screen_payload["actions"][0]["action_id"] == "submit"
    assert screen_payload["elements"][0]["source_refs"][0]["segment_id"] == ("seg_c4b811_0007")
    assert screen_payload["actions"][0]["source_refs"][0]["segment_id"] == ("seg_c4b811_0008")


def test_traceability_and_inference_metadata_survive_a_rename() -> None:
    """Citations, confidences and inference reasons are carried through verbatim."""
    payload = draft("auth/login")
    payload["screens"][0]["source_refs"] = [
        {"segment_id": "seg_c4b811_0003", "confidence": "explicit"},
        {
            "segment_id": "seg_c4b811_0004",
            "confidence": "inferred",
            "inference_reason": "the capture recorded a login form at this route",
        },
    ]
    normalized, _ = normalize_walkthrough_screen_ids(payload)
    refs = normalized["screens"][0]["source_refs"]

    assert [r["segment_id"] for r in refs] == ["seg_c4b811_0003", "seg_c4b811_0004"]
    assert refs[1]["confidence"] == "inferred"
    assert refs[1]["inference_reason"] == ("the capture recorded a login form at this route")


def test_a_payload_that_is_not_a_draft_passes_straight_through() -> None:
    """No screens, nothing to do - including for a stage that returns something else."""
    for payload in ({"navigation": []}, {"screens": "not a list"}, [], None, "text"):
        normalized, renames = normalize_walkthrough_screen_ids(payload)
        assert renames == {}
        assert normalized is payload


# --- 4. the guard: walkthrough only ---------------------------------------------


def test_the_walkthrough_draft_accepts_the_live_toolshop_shape() -> None:
    """End to end on the real failure, through the contract that now admits it."""
    payload = draft(*TOOLSHOP_VALID, *TOOLSHOP_INVALID, entry="home")
    parsed = WalkthroughFlowDraft.model_validate(payload)
    ids = [s.screen_id for s in parsed.screens]

    assert ids[: len(TOOLSHOP_VALID)] == list(TOOLSHOP_VALID), "valid ids unchanged"
    assert ids[len(TOOLSHOP_VALID) :] == [
        "product-01m5ma4df9tq943phdsdqt5qwy",
        "product-01m5ma4dfvhvxsx9t18sd85mbw",
        "product-01m5ma4djmfx8s5ag2fjrex7sp",
        "auth-login",
    ]
    assert len(set(ids)) == len(ids)
    assert parsed.entry_screen_id == "home"


def test_the_base_contract_still_refuses_the_same_shape() -> None:
    """**Nothing is relaxed.** `FlowDraft` is exactly as strict as it was.

    This is what makes the fix additive: the normaliser is a separate type, not
    a loosened rule, so any path still using the base contract is unaffected.
    """
    payload = draft("home", "auth/login", entry="home")
    with pytest.raises(ValidationError) as exc:
        FlowDraft.model_validate(payload)
    assert any("screens" in ".".join(str(p) for p in e["loc"]) for e in exc.value.errors())


def test_the_document_path_still_refuses_a_route_shaped_screen_id() -> None:
    """**The pipeline separation, asserted on the document contract itself.**

    A document names screens the way its prose does, so a slash in a screen id
    there is a defect rather than a convention, and it must still be reported
    as one. `DocumentBatchDraft` does not inherit the normaliser.
    """
    payload = {
        "name": "Spec",
        "screens": [
            {
                "screen_id": "auth/login",
                "name": "Sign in",
                "elements": [],
                "actions": [],
                "source_refs": [ref()],
            }
        ],
        "source_refs": [ref()],
    }
    with pytest.raises(ValidationError):
        DocumentBatchDraft.model_validate(payload)


def test_the_normaliser_is_applied_at_exactly_one_call_site() -> None:
    """The guard's location, pinned.

    If a second path ever opts in, it does so by passing
    `base=WalkthroughFlowDraft` explicitly - which is visible here rather than
    hidden in a conditional inside a shared contract.
    """
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "app" / "flow" / "service.py").read_text(
        encoding="utf-8"
    )

    assert source.count("base=WalkthroughFlowDraft") == 1
    assert source.count("else WalkthroughFlowDraft") == 1
    # And it is the capture stage-1 schema, not any document or transcript one.
    assert "stage1_schema = (" in source


def test_the_document_and_transcript_drafts_do_not_inherit_the_normaliser() -> None:
    """Checked by type, so a future shared base cannot smuggle it in."""
    assert not issubclass(DocumentBatchDraft, WalkthroughFlowDraft)
    assert issubclass(WalkthroughFlowDraft, FlowDraft)
    assert issubclass(DocumentBatchDraft, FlowDraft)
