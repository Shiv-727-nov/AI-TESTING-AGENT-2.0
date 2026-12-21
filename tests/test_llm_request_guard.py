"""Pre-call request checks, and the CampusOne 400 reproduced from its own run.

Offline throughout. The schemas these tests measure are built by the real
builders from `app.flow.staged` and reduced by the real
`app.llm.gemini.gemini_response_schema`, so what is measured is what would
actually be posted — but nothing is ever posted. No provider is constructed and
no network call is made.

`CAMPUSONE_SHAPE` and `CIVICDESK_SHAPE` are recorded from the two real
`processing_run_chunks` rows named in each test, reduced to **IDs only**: no
screen names, descriptions, URLs, element text or document content. They are the
part of the evidence that reproduces the failure and the part that is safe to
commit.
"""

import json

import pytest

from app.flow.staged import (
    build_navigation_model,
    build_scoped_navigation_model,
)
from app.llm.gemini import gemini_response_schema
from app.llm.request_guard import (
    SchemaBudget,
    Severity,
    check_request,
    profile_response_schema,
)
from app.schemas.flow import Screen

MODEL = "gemini-3-flash-preview"

#: Run b8b496ef-6b72-4429-ae1e-52d1d4bee62f, project "UAT", 2026-10-24 19:09 IST.
#: Three `flow_reconstruction_document_screens` chunks completed and
#: checkpointed; the `flow_reconstruction_document_navigation` call that
#: followed them was refused with HTTP 400. 25 screens, 21 unique — the three
#: batches each chose their own naming convention, so `assignments`, `results`,
#: `fees` and `support` appear twice.
CAMPUSONE_SHAPE: list[tuple[str, list[str]]] = [
    ("sign-in", ["sign-in-action", "recover-account-action"]),
    ("dashboard", ["view-status"]),
    (
        "course-registration",
        ["search-courses", "add-course", "drop-course", "confirm-registration"],
    ),
    ("timetable-attendance", ["view-sessions", "submit-correction"]),
    ("assignments", ["submit-assignment"]),
    ("results", ["view-results"]),
    ("fees", ["make-payment"]),
    ("helpdesk", ["create-ticket", "add-reply-action"]),
    ("account-recovery", ["submit-identifier"]),
    ("login", ["sign-in"]),
    ("student_dashboard", ["refresh-dashboard"]),
    ("student_profile", ["edit-contact-fields"]),
    ("course_registration", ["search-offerings", "add-course", "drop-course"]),
    ("timetable_attendance", ["submit-attendance-correction"]),
    ("assignments", ["submit-assignment", "retry-submission"]),
    ("results", ["refresh-results"]),
    ("fees", ["confirm-simulated-payment", "retry-declined-payment"]),
    ("support", ["create-ticket", "add-reply"]),
    ("identity", ["lockout", "session-invalidation"]),
    ("student-records", ["edit-student-data"]),
    ("registration", ["perform-registration"]),
    ("academic-activity", ["submit-assignment"]),
    ("assessment", ["view-results"]),
    ("finance", ["process-simulated-payment"]),
    ("support", ["assign-ticket"]),
]

#: Run 273d8bb9-4ad1-4861-9889-b790e8f7b7c1, "CivicDesk UAT Intermediate",
#: 2026-10-23 17:30 IST. The same document path, the same prompt version, the
#: same navigation builder — and the provider accepted it. 17 screens, 9 unique.
CIVICDESK_SHAPE: list[tuple[str, list[str]]] = [
    ("pub-01", ["go-to-sign-in", "go-to-create-account", "perform-search"]),
    ("auth-01", ["submit-sign-in", "submit-create-account"]),
    ("dash-01", ["navigate-to-directory"]),
    ("srv-01", ["update-search", "apply-category", "reset-filters"]),
    ("srv-02", ["initiate-request", "go-back-to-list"]),
    ("req-01", ["submit-form", "cancel-form"]),
    ("req-02", ["go-to-dashboard"]),
    ("prof-01", ["perform-sign-out", "save-profile"]),
    ("pub-01", ["visit-directory"]),
    ("auth-01", ["sign-in", "create-account"]),
    ("dash-01", []),
    ("srv-01", ["search"]),
    ("srv-02", ["initiate-request"]),
    ("req-01", ["submit-request", "cancel-request"]),
    ("req-02", ["select-request", "back-to-list"]),
    ("prof-01", ["save-profile", "sign-out"]),
    (
        "uat-sign-off-checklist",
        [
            "approve-flow-review",
            "revise-flow-review",
            "approve-test-suite",
            "execute-export",
            "accept-specification",
            "reject-specification",
        ],
    ),
]


def screens_from(shape: list[tuple[str, list[str]]]) -> list[Screen]:
    """Minimal valid `Screen` objects carrying only the IDs that shape a schema.

    The navigation schema is built from `screen_id` and each screen's
    `action_id`s and nothing else, so a shape of IDs reproduces the exact
    request the provider saw without carrying any recorded document content.
    """
    return [
        Screen.model_validate(
            {
                "screen_id": screen_id,
                "name": screen_id,
                "actions": [
                    {"action_id": action_id, "description": "recorded shape"}
                    for action_id in action_ids
                ],
            }
        )
        for screen_id, action_ids in shape
    ]


def navigation_schema(shape: list[tuple[str, list[str]]]) -> dict:
    """The reduced document-path navigation schema, as it would be posted."""
    model = build_scoped_navigation_model(screens_from(shape), require_source_refs=True)
    return gemini_response_schema(model)


# --- the CampusOne failure, reproduced ------------------------------------------


def test_the_campusone_navigation_request_is_flagged_before_it_is_sent() -> None:
    """The check that would have caught run b8b496ef without spending anything.

    Three dimensions of the real request measure past the largest value this
    deployment has a recorded success at. `check_request` is pure, so this is
    the whole cost of finding that out.
    """
    check = check_request(
        model=MODEL,
        max_output_tokens=16_000,
        thinking_level=None,
        response_schema=navigation_schema(CAMPUSONE_SHAPE),
    )

    codes = {finding.code for finding in check.warnings}
    assert codes == {
        "schema_bytes_above_observed",
        "schema_any_of_above_observed",
        "schema_enums_above_observed",
    }
    # Every finding is a WARNING, never BLOCKING: the thresholds are observations
    # and the provider's own reason for the 400 was never preserved, so refusing
    # the request on them would be asserting a limit nobody has measured.
    assert check.ok, "an observation must not block a request"
    assert not check.blocking


def test_the_civicdesk_navigation_request_that_succeeded_is_not_flagged() -> None:
    """The control. Without it, the check above only proves it flags everything.

    Same pipeline, same prompt version, same builder, same ceiling — and the
    provider accepted it. A check that warned here would be noise.
    """
    check = check_request(
        model=MODEL,
        max_output_tokens=16_000,
        response_schema=navigation_schema(CIVICDESK_SHAPE),
    )

    assert check.warnings == ()
    assert check.ok


def test_the_navigation_schema_grows_with_every_declared_screen() -> None:
    """The mechanism: one `anyOf` variant per screen, with nothing capping it.

    This is what made the two runs differ. The builder is correct — per-screen
    action scoping is what it exists for — but its output size is a function of
    the flow's width and no caller bounds it.
    """
    unique = list(dict(CAMPUSONE_SHAPE).items())
    small = profile_response_schema(navigation_schema(unique[:5]))
    large = profile_response_schema(navigation_schema(unique[:20]))

    assert large.any_of_count > small.any_of_count
    assert large.byte_size > small.byte_size * 2
    # Linear, not exponential — worth pinning, because a superlinear growth
    # would make a screen cap the only possible remedy.
    per_screen = (large.byte_size - small.byte_size) / 15
    assert 500 < per_screen < 5_000


def test_the_recorded_profiles_match_what_the_runs_actually_sent() -> None:
    """Pins the numbers `SchemaBudget` documents as its provenance.

    If a builder change moves these, the budget's notes become false and this
    test is where that is noticed.
    """
    accepted = profile_response_schema(navigation_schema(CIVICDESK_SHAPE))
    refused = profile_response_schema(navigation_schema(CAMPUSONE_SHAPE))

    assert (accepted.byte_size, accepted.any_of_count, accepted.enum_count) == (10_775, 20, 28)
    assert (refused.byte_size, refused.any_of_count, refused.enum_count) == (28_594, 44, 64)
    assert SchemaBudget().max_byte_size == accepted.byte_size
    assert SchemaBudget().max_any_of_count == accepted.any_of_count
    assert SchemaBudget().max_enum_count == accepted.enum_count


# --- output-token settings --------------------------------------------------------


def test_an_output_ceiling_above_the_model_maximum_blocks() -> None:
    """The model declares 65,536; above it is a known-bad request, not a guess."""
    check = check_request(model=MODEL, max_output_tokens=70_000)

    assert not check.ok
    (finding,) = check.blocking
    assert finding.code == "output_ceiling_above_model_maximum"
    assert finding.detail == {"requested": 70_000, "supported": 65_536, "model": MODEL}


def test_an_output_ceiling_above_the_observed_maximum_only_warns() -> None:
    """40,000 is the largest *recorded success*; 50,000 is admissible, unproven."""
    check = check_request(model=MODEL, max_output_tokens=50_000)

    assert check.ok
    (finding,) = check.warnings
    assert finding.code == "output_ceiling_above_observed"
    assert finding.detail["observed"] == 40_000


def test_an_output_ceiling_within_the_observed_maximum_is_silent() -> None:
    assert check_request(model=MODEL, max_output_tokens=16_000).findings == ()


def test_an_unknown_model_leaves_the_ceiling_unchecked_rather_than_refusing() -> None:
    """Refusing on ignorance is how a working configuration gets blocked.

    This is the bug the capability table already hit once: an assumed 16,000
    default for unlisted models refused a working 32,000 stage-1 ceiling at
    startup. `INFO`, not `BLOCKING`.
    """
    check = check_request(model="some-unlisted-model", max_output_tokens=32_000)

    assert check.ok
    (finding,) = check.findings
    assert finding.severity is Severity.INFO
    assert finding.code == "output_ceiling_unverified"


# --- thinking settings -----------------------------------------------------------


def test_a_thinking_level_the_model_does_not_define_blocks() -> None:
    check = check_request(model=MODEL, thinking_level="extreme")

    assert not check.ok
    (finding,) = check.blocking
    assert finding.code == "thinking_level_not_supported"
    assert finding.detail["supported"] == ["minimal", "low", "medium", "high"]


@pytest.mark.parametrize("level", ["minimal", "low", "medium", "high"])
def test_every_level_the_model_declares_is_accepted(level: str) -> None:
    assert check_request(model=MODEL, thinking_level=level).findings == ()


def test_a_thinking_level_on_an_unlisted_model_is_unchecked_not_refused() -> None:
    check = check_request(model="some-unlisted-model", thinking_level="high")

    assert check.ok
    (finding,) = check.findings
    assert finding.severity is Severity.INFO
    assert finding.code == "thinking_support_unknown"


# --- the module's own promises ----------------------------------------------------


def test_the_guard_never_modifies_the_request_it_is_given() -> None:
    """No silent stripping and no silent lowering — the whole contract.

    A guard that quietly reduced a request would make
    `GET /api/v1/llm/configuration` and preflight report a request that was
    never sent, which is the class of mismatch the ceiling checks exist to
    prevent.
    """
    schema = navigation_schema(CAMPUSONE_SHAPE)
    before = json.dumps(schema, sort_keys=True)

    check = check_request(model=MODEL, max_output_tokens=70_000, response_schema=schema)

    assert json.dumps(schema, sort_keys=True) == before, "the schema was mutated"
    assert check.schema_profile is not None, "measured, not changed"


def test_findings_are_ordered_worst_first() -> None:
    check = check_request(
        model=MODEL,
        max_output_tokens=70_000,
        thinking_level="extreme",
        response_schema=navigation_schema(CAMPUSONE_SHAPE),
    )

    severities = [finding.severity for finding in check.findings]
    assert severities == sorted(
        severities, key=lambda s: {"blocking": 0, "warning": 1, "info": 2}[s]
    )
    assert check.findings[0].severity is Severity.BLOCKING


def test_the_profile_counts_a_oneof_union_as_a_union() -> None:
    """A caller may profile a raw Pydantic schema or a reduced one.

    `gemini_response_schema` rewrites `oneOf` to `anyOf`, so counting only one
    of the two would make the same model measure differently depending on which
    side of the reduction it was sampled.
    """
    raw = {"oneOf": [{"type": "string"}, {"type": "integer"}]}
    reduced = {"anyOf": [{"type": "string"}, {"type": "integer"}]}

    assert profile_response_schema(raw).any_of_count == 1
    assert profile_response_schema(reduced).any_of_count == 1


def test_a_caller_may_supply_its_own_budget() -> None:
    """The thresholds are data, not constants baked into the check."""
    schema = navigation_schema(CIVICDESK_SHAPE)

    assert check_request(model=MODEL, response_schema=schema).warnings == ()
    strict = check_request(
        model=MODEL, response_schema=schema, budget=SchemaBudget(max_byte_size=100)
    )
    assert {f.code for f in strict.warnings} == {"schema_bytes_above_observed"}


# --- pipeline isolation -----------------------------------------------------------


def test_the_walkthrough_navigation_builder_is_untouched_by_this_work() -> None:
    """The Playwright path uses `build_navigation_model`, not the scoped builder.

    Measured rather than asserted by inspection: the two builders produce
    different schemas, and the walkthrough one carries no per-screen variants at
    all, so nothing about the document path's size problem reaches it.
    """
    screens = screens_from(CAMPUSONE_SHAPE)
    # The walkthrough builder takes flat ID sequences, not screens: its whole
    # difference from the scoped builder is that it does not know which action
    # belongs to which screen.
    screen_ids = list(dict.fromkeys(s.screen_id for s in screens))
    action_ids = list(dict.fromkeys(a.action_id for s in screens for a in s.actions))
    walkthrough = profile_response_schema(
        gemini_response_schema(build_navigation_model(screen_ids, action_ids))
    )
    document = profile_response_schema(navigation_schema(CAMPUSONE_SHAPE))

    assert walkthrough.any_of_count < document.any_of_count
    assert walkthrough.byte_size < document.byte_size
    # The walkthrough schema flattens action IDs into one enum across screens;
    # the document schema scopes them per screen. That difference is the point,
    # and it is what makes only one of them grow with the flow's width.
    assert walkthrough.largest_enum >= document.largest_enum


def test_requiring_source_refs_does_not_change_the_union_breadth() -> None:
    """The document path's `require_source_refs=True` is not what grew the schema.

    Worth pinning separately: `source_refs` became required on this path on
    2026-10-23, one day before the failure, which makes it the obvious suspect.
    It adds bytes and no `anyOf` branches, so the variant count — the dimension
    that doubled between the accepted and refused runs — is unaffected by it.
    """
    screens = screens_from(CAMPUSONE_SHAPE)
    without = profile_response_schema(
        gemini_response_schema(build_scoped_navigation_model(screens, require_source_refs=False))
    )
    with_refs = profile_response_schema(
        gemini_response_schema(build_scoped_navigation_model(screens, require_source_refs=True))
    )

    assert with_refs.any_of_count == without.any_of_count
    assert with_refs.enum_count == without.enum_count
    assert with_refs.byte_size > without.byte_size
