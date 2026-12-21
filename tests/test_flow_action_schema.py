"""Stage-1b action schema selection, and the screen width that broke a run.

The YTM reconstruction of 2026-10-30 (project `a2a51f36`, run `e9a9ca5d`) got
through seven stage-1 batches and two stage-1b screens and then stopped: the
third stage-1b request was for a screen stage 1 had declared **222** elements
on, and `build_screen_actions_model` turns a screen's element ids into one
`enum`. Vertex refused it with HTTP 400 `INVALID_ARGUMENT`. That refusal is the
whole of the reported `502`, and the `404` on the project's flow that followed
it.

The run contains its own control, which is what makes this measurable rather
than a guess — three requests, one model, one endpoint, one ceiling, one
thinking setting, one schema shape, differing in nothing but that count:

| screen   | element ids | fingerprint    | provider      |
|----------|-------------|----------------|---------------|
| `search` | 73          | `e652a99aea2a` | accepted      |
| `home`   | 125         | `8a00111d4baf` | accepted      |
| `watch`  | 222         | `0c4db506083e` | refused (400) |

Those three fingerprints are reproduced below from the real element ids, so the
request this file reasons about is provably the request that was sent.

**The matrix is parameterized on width, not written around YTM.** A screen is
as wide as the application is, so the defect class is "a screen wider than the
provider will enumerate" and `WIDTHS` is what the tests range over.

Offline throughout. Schemas are built by the real builders and reduced by the
real `gemini_response_schema`, so every measurement describes a request that
would actually be posted — but nothing is posted and no provider is
constructed.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from app.core.errors import LLMError
from app.flow.action_schema import (
    PROFILE_DETAIL_KEY,
    STRATEGY_DETAIL_KEY,
    ActionStrategy,
    plan_screen_actions_schema,
    run_with_action_schema_fallback,
)
from app.flow.staged import (
    ScreenActions,
    build_compact_screen_actions_model,
    build_screen_actions_model,
)
from app.llm.gemini import gemini_response_schema, schema_fingerprint
from app.llm.request_guard import (
    SchemaBudget,
    check_request,
    profile_response_schema,
    schema_budget_for,
)

MODEL = "gemini-3-flash-preview"
SEG = "seg_a56bf4_0024"

#: Screen widths worth asking about: well inside the observed bound, just under
#: it, the largest accepted in a real run, and the one that was refused.
WIDTHS = [1, 4, 40, 73, 124, 125, 126, 222, 400]


#: The element ids stage 1 declared in the YTM run, checked in so the
#: fingerprint comparison below is reproducible without a database. Element ids
#: only — no page text, no URL, no user data.
YTM_FIXTURE = Path(__file__).parent / "fixtures" / "ytm_screen_widths" / "declared_elements.json"


@pytest.fixture(scope="module")
def ytm_element_ids() -> dict[int, list[str]]:
    """`{width: element_ids}` for the run's screens, keyed by how many there are."""
    declared = json.loads(YTM_FIXTURE.read_text(encoding="utf-8"))["screens"]
    return {len(screen["element_ids"]): list(screen["element_ids"]) for screen in declared.values()}


def element_ids(count: int, *, prefix: str = "el") -> list[str]:
    return [f"{prefix}-{index:04d}" for index in range(count)]


def action_payload(element_id: str | None) -> dict[str, Any]:
    """One `Action`, in the shape either schema parses."""
    return {
        "actions": [
            {
                "action_id": "a1",
                "description": "Click the control",
                "element_id": element_id,
                "source_refs": [{"segment_id": SEG, "confidence": "explicit"}],
            }
        ]
    }


# --- 1. the dimension that was measured but never checked ----------------------


def test_the_largest_single_enum_is_a_bound_of_its_own() -> None:
    """`SchemaBudget` had four aggregate bounds and the refused request met all.

    This is the finding, stated as a test: at 222 element ids the schema is
    about 5KB with three `anyOf` and two `enum` keywords, which is inside every
    bound the guard carried. Only `largest_enum` is extreme, and
    `profile_response_schema` had always measured it while `check_request`
    never looked.
    """
    reduced = gemini_response_schema(build_screen_actions_model(element_ids(222)))
    profile = profile_response_schema(reduced)
    budget = SchemaBudget()

    assert profile.byte_size < budget.max_byte_size
    assert profile.any_of_count < budget.max_any_of_count
    assert profile.enum_count < budget.max_enum_count
    assert profile.max_depth < budget.max_depth
    # ...and yet:
    assert profile.largest_enum > budget.max_enum_values

    codes = {
        finding.code for finding in check_request(model=MODEL, response_schema=reduced).findings
    }
    assert "schema_enum_values_above_observed" in codes


def test_the_bound_is_what_a_real_run_had_accepted() -> None:
    """125 was accepted and 222 refused, in one run, so the bound sits between."""
    budget = schema_budget_for(MODEL)

    assert 125 <= budget.max_enum_values < 222
    assert any("125" in note for note in budget.notes), "the evidence is recorded"
    assert any("0c4db506083e" in note for note in budget.notes), "including the refused request"


@pytest.mark.parametrize("width", WIDTHS)
def test_the_enumerated_schema_is_the_only_one_that_grows_with_the_screen(
    width: int,
) -> None:
    """The property the defect turns on, and the property the fix relies on."""
    ids = element_ids(width)
    enumerated = profile_response_schema(gemini_response_schema(build_screen_actions_model(ids)))
    compact = profile_response_schema(
        gemini_response_schema(build_compact_screen_actions_model(ids))
    )

    assert enumerated.largest_enum >= width - 1
    # The compact schema's only enum is `SourceConfidence`, whatever the width.
    assert compact.largest_enum <= 2


# --- 2. selection ---------------------------------------------------------------


@pytest.mark.parametrize("width", [1, 4, 40, 73, 124, 125])
def test_a_screen_narrow_enough_keeps_the_enumerated_schema(width: int) -> None:
    """Unchanged behaviour, which is most of the point.

    The enumerated schema is the only one that refuses an undeclared element at
    decode time, so it stays the default and stays the preference. Every screen
    that fits keeps it.
    """
    plan = plan_screen_actions_schema(element_ids(width), model_name=MODEL)

    assert plan.primary.strategy is ActionStrategy.ENUMERATED
    assert plan.primary.within_budget
    assert plan.fallback is not None
    assert plan.fallback.strategy is ActionStrategy.COMPACT


@pytest.mark.parametrize("width", [126, 222, 400])
def test_a_screen_too_wide_to_enumerate_is_sent_compact(width: int) -> None:
    plan = plan_screen_actions_schema(element_ids(width), model_name=MODEL)

    assert plan.primary.strategy is ActionStrategy.COMPACT
    assert plan.primary.within_budget
    assert "schema_enum_values_above_observed" in plan.reason
    # The alternative is kept: the bound is an observation, not a vendor limit.
    assert plan.fallback is not None
    assert plan.fallback.strategy is ActionStrategy.ENUMERATED


def test_a_screen_with_no_declared_elements_is_unaffected() -> None:
    """Null-only either way, which is the strictly honest constraint."""
    plan = plan_screen_actions_schema([], model_name=MODEL)

    assert plan.primary.strategy is ActionStrategy.ENUMERATED
    for strategy in (build_screen_actions_model(()), build_compact_screen_actions_model(())):
        assert strategy.model_validate(action_payload(None)).actions[0].element_id is None
        with pytest.raises(ValidationError):
            strategy.model_validate(action_payload("el-0000"))


@pytest.mark.parametrize("forced", list(ActionStrategy))
def test_forcing_a_strategy_still_measures_and_still_reports(
    forced: ActionStrategy,
) -> None:
    plan = plan_screen_actions_schema(element_ids(222), model_name=MODEL, force=forced)

    assert plan.primary.strategy is forced
    assert "requested explicitly" in plan.reason
    assert plan.to_metrics()["primary"]["largest_enum"] >= 0


def test_a_budget_nothing_fits_still_sends_the_smaller_request() -> None:
    """Both candidates past the bound is a state, not a crash."""
    impossible = SchemaBudget(
        max_byte_size=1, max_any_of_count=0, max_enum_count=0, max_enum_values=0
    )
    plan = plan_screen_actions_schema(element_ids(222), model_name=MODEL, budget=impossible)

    assert plan.primary.strategy is ActionStrategy.COMPACT
    assert "neither schema" in plan.reason


# --- 3. nothing is given up except when a bad reference is caught ---------------


@pytest.mark.parametrize("width", [1, 126, 222, 400])
def test_every_declared_element_stays_legal_however_wide_the_screen(width: int) -> None:
    """**No element is withheld to make the request smaller.**

    This is the requirement the fix exists to honour: narrowing a wide screen's
    element list to fit a ceiling would make that screen unreconstructable,
    which is the failure being fixed rather than a smaller version of it. Every
    id a 400-element screen declares is still a legal answer.
    """
    ids = element_ids(width)
    model = plan_screen_actions_schema(ids, model_name=MODEL).primary.model

    for element_id in ids:
        parsed = model.model_validate(action_payload(element_id))
        assert parsed.actions[0].element_id == element_id


@pytest.mark.parametrize("width", [126, 222, 400])
def test_the_compact_schema_still_refuses_an_undeclared_element(width: int) -> None:
    """The closed set is still closed; only *when* it is enforced moved.

    The enumerated schema gets this from constrained decoding for free. The
    compact one validates it on the parsed response, which is a repairable
    output failure — so the model is told what it got wrong and asked again,
    within `flow_repair_attempts`, rather than the reference surviving to
    assembly.
    """
    ids = element_ids(width)
    model = plan_screen_actions_schema(ids, model_name=MODEL).primary.model

    with pytest.raises(ValidationError) as caught:
        model.model_validate(action_payload("el-not-on-this-screen"))

    assert "does not match any element declared on this screen" in str(caught.value)


def test_the_compact_schema_keeps_source_refs_required() -> None:
    """A decoder offered 'close the object' before the citation takes it."""
    reduced = gemini_response_schema(build_compact_screen_actions_model(element_ids(222)))
    # `actions.items` is a `$ref`, so the required list lives on the definition.
    action = reduced["$defs"]["CompactScreenAction"]

    assert "source_refs" in action["required"]

    with pytest.raises(ValidationError):
        build_compact_screen_actions_model(element_ids(4)).model_validate(
            {"actions": [{"action_id": "a1", "description": "d", "element_id": "el-0000"}]}
        )


@pytest.mark.parametrize("width", [4, 222])
def test_neither_schema_leaks_its_narrowing_into_the_artifact(width: int) -> None:
    """Both re-validate through the base contract, as stage 1b already did."""
    ids = element_ids(width)
    model = plan_screen_actions_schema(ids, model_name=MODEL).primary.model
    returned = model.model_validate(action_payload(ids[0]))

    plain = ScreenActions.model_validate(returned.model_dump())

    assert [action.element_id for action in plain.actions] == [ids[0]]
    assert type(plain) is ScreenActions


# --- 4. the refused request, reproduced ----------------------------------------


@pytest.mark.parametrize(
    ("width", "fingerprint", "outcome"),
    [
        (73, "e652a99aea2a", "accepted"),
        (125, "8a00111d4baf", "accepted"),
        (222, "0c4db506083e", "refused"),
    ],
)
def test_the_run_s_own_three_requests_are_reproducible(
    width: int, fingerprint: str, outcome: str, ytm_element_ids: dict[int, list[str]]
) -> None:
    """The fingerprints in the module docstring, from the real element ids.

    `schema_fingerprint` digests the *reduced* schema — what was posted — so a
    match means this file is reasoning about the request the provider actually
    saw, not a reconstruction of it. The ids come from the checked-in fixture,
    so this needs no database and cannot drift with one.
    """
    ids = ytm_element_ids[width]
    sent = gemini_response_schema(build_screen_actions_model(ids))

    assert schema_fingerprint(sent) == fingerprint

    plan = plan_screen_actions_schema(ids, model_name=MODEL)
    expected = ActionStrategy.ENUMERATED if outcome == "accepted" else ActionStrategy.COMPACT
    assert plan.primary.strategy is expected


# --- 5. recovery, bounded ------------------------------------------------------


def _refusal() -> LLMError:
    """A provider request rejection in the shape `app.diagnostics` reads."""
    return LLMError(
        "provider rejected the request (400)",
        details={
            "status_code": 400,
            "status": "INVALID_ARGUMENT",
            "provider_message": "Request contains an invalid argument.",
            "error_type": "ClientError",
            "response_schema": "DeclaredScreenActions",
        },
    )


def test_a_refused_enumerated_schema_is_retried_once_with_the_compact_one() -> None:
    """The bound is structural: the retry carries no fallback of its own."""
    plan = plan_screen_actions_schema(element_ids(40), model_name=MODEL)
    assert plan.primary.strategy is ActionStrategy.ENUMERATED

    sent: list[str] = []

    def call(schema: type[BaseModel]) -> str:
        sent.append(schema.__name__)
        if len(sent) == 1:
            raise _refusal()
        return "ok"

    assert run_with_action_schema_fallback(plan, call) == "ok"
    assert sent == ["DeclaredScreenActions", "CompactScreenActions"]


def test_an_unchanged_rejected_request_is_never_resent() -> None:
    """Two refusals stop, rather than cycling between two schemas."""
    plan = plan_screen_actions_schema(element_ids(40), model_name=MODEL)
    sent: list[str] = []

    def always_refused(schema: type[BaseModel]) -> str:
        sent.append(schema.__name__)
        raise _refusal()

    with pytest.raises(LLMError):
        run_with_action_schema_fallback(plan, always_refused)

    assert sent == ["DeclaredScreenActions", "CompactScreenActions"]
    assert len(sent) == len(set(sent)), "no schema was sent twice"


@pytest.mark.parametrize(
    "details",
    [
        {"status_code": 429, "status": "RESOURCE_EXHAUSTED"},
        {"stop_reason": "MAX_TOKENS"},
        {"output_problems": [{"loc": "actions.0", "type": "missing"}]},
    ],
)
def test_a_failure_that_is_not_about_the_request_shape_propagates(
    details: dict[str, Any],
) -> None:
    """A rate limit, a truncation and bad output all have their own handling.

    Swapping the schema addresses none of them, and spending a second call to
    prove that is the cost this guards against.
    """
    plan = plan_screen_actions_schema(element_ids(40), model_name=MODEL)
    sent: list[str] = []

    def call(schema: type[BaseModel]) -> str:
        sent.append(schema.__name__)
        raise LLMError("not a schema problem", details=dict(details))

    with pytest.raises(LLMError):
        run_with_action_schema_fallback(plan, call)

    assert sent == ["DeclaredScreenActions"]


def test_the_strategy_that_was_sent_is_stamped_on_the_failure() -> None:
    """'Which schema did that run send?' is the first question a 400 raises."""
    plan = plan_screen_actions_schema(element_ids(222), model_name=MODEL)

    def refuse(schema: type[BaseModel]) -> str:
        raise _refusal()

    with pytest.raises(LLMError) as caught:
        run_with_action_schema_fallback(plan, refuse)

    details = caught.value.details
    assert details[STRATEGY_DETAIL_KEY] == str(ActionStrategy.ENUMERATED)
    assert details[PROFILE_DETAIL_KEY]["largest_enum"] >= 222
    assert "reason" in details[PROFILE_DETAIL_KEY]


def test_both_stamped_keys_survive_the_diagnostic_sanitizer() -> None:
    """They are useless if the allowlist drops them on the way to the capture."""
    from app.diagnostics import diagnose

    plan = plan_screen_actions_schema(element_ids(222), model_name=MODEL)

    def refuse(schema: type[BaseModel]) -> str:
        raise _refusal()

    with pytest.raises(LLMError) as caught:
        run_with_action_schema_fallback(plan, refuse)

    payload = diagnose(caught.value).to_ui_payload()
    evidence = payload.get("evidence", payload)
    assert STRATEGY_DETAIL_KEY in evidence
    assert PROFILE_DETAIL_KEY in evidence
