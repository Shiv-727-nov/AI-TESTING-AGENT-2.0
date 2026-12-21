"""Shared M3 flow fixtures.

Canonical segment IDs throughout (`seg_<doc-short-id>_<ordinal>`), unlike
`tests/factories.py`, whose `seg-001` style predates the canonical-ID rule and
is reported as malformed by `app.flow.traceability`.

Everything here is pure data: no database, no provider, no session. The
`ingested_*` helpers describe what a project's segments look like *after*
ingestion so service and prompt tests can work without Postgres.
"""

from typing import Any

from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from tests.factories import replaced

#: Two documents, so cross-document ordering and "another project's segments"
#: can both be exercised.
DOC_A = "7f3a91"
DOC_B = "a2b8c4"


def segment_id(ordinal: int, doc_short_id: str = DOC_A) -> str:
    """A canonical segment ID, the way `app.core.ids.make_segment_id` mints them."""
    return f"seg_{doc_short_id}_{ordinal:04d}"


def explicit_ref(ordinal: int, doc_short_id: str = DOC_A) -> dict[str, Any]:
    """A reference whose segment states the claim outright."""
    return {"segment_id": segment_id(ordinal, doc_short_id), "confidence": "explicit"}


def inferred_ref(
    ordinal: int,
    reason: str | None = "Implied by the surrounding section",
    doc_short_id: str = DOC_A,
) -> dict[str, Any]:
    """A derived reference. Pass `reason=None` to omit the inference reason."""
    ref: dict[str, Any] = {
        "segment_id": segment_id(ordinal, doc_short_id),
        "confidence": "inferred",
    }
    if reason is not None:
        ref["inference_reason"] = reason
    return ref


def malformed_ref(segment_id_value: str = "seg_bad") -> dict[str, Any]:
    """A reference whose ID is not a canonical segment ID.

    The default survives the `Identifier` pattern (so a `Flow` still validates)
    but fails canonical parsing, which is the case traceability must catch.
    """
    return {"segment_id": segment_id_value, "confidence": "explicit"}


#: The segments the fixture project owns. Anything else is an unknown segment.
ALLOWED_SEGMENT_IDS = frozenset(segment_id(i) for i in range(8))

#: Claims in `canonical_flow_data()` that must carry refs, in walker order.
CLAIM_PATHS = [
    "screens[0]",
    "screens[0].elements[0]",
    "screens[0].elements[0].validations[0]",
    "screens[0].elements[1]",
    "screens[0].elements[1].validations[0]",
    "screens[0].elements[2]",
    "screens[0].actions[0]",
    "screens[0].rules[0]",
    "screens[1]",
    "navigation[0]",
    "rules[0]",
]

CLAIM_COUNT = len(CLAIM_PATHS)
#: One reference per claim, citing 8 distinct segments (two are cited twice or
#: more), so duplicate handling is exercised by the default fixture.
REF_COUNT = 11
DISTINCT_CITED = 8


def canonical_flow_data() -> dict[str, Any]:
    """A fully-sourced login flow, as parsed LLM JSON output."""
    return {
        "name": "User login",
        "description": "Sign in and land on the dashboard",
        "entry_screen_id": "login",
        "screens": [
            {
                "screen_id": "login",
                "name": "Login",
                "description": "Email and password sign-in form",
                "elements": [
                    {
                        "element_id": "email",
                        "label": "Email",
                        "element_type": "text_input",
                        "required": True,
                        "validations": [
                            {
                                "description": "Must be a valid email address",
                                "kind": "format",
                                "error_message": "Enter a valid email",
                                "source_refs": [explicit_ref(1)],
                            }
                        ],
                        "source_refs": [explicit_ref(1)],
                    },
                    {
                        "element_id": "password",
                        "label": "Password",
                        "element_type": "password_input",
                        "required": True,
                        "validations": [
                            {
                                "description": "At least 8 characters",
                                "kind": "length",
                                "source_refs": [inferred_ref(3, "The password policy applies")],
                            }
                        ],
                        "source_refs": [explicit_ref(2)],
                    },
                    {
                        "element_id": "submit",
                        "label": "Sign in",
                        "element_type": "button",
                        "source_refs": [explicit_ref(1)],
                    },
                ],
                "actions": [
                    {
                        "action_id": "submit-login",
                        "description": "Click Sign in",
                        "element_id": "submit",
                        "outcome": "Credentials are verified",
                        "source_refs": [explicit_ref(4)],
                    }
                ],
                "rules": [
                    {
                        "rule_id": "lockout",
                        "description": "Account locks after 5 failed attempts",
                        "source_refs": [inferred_ref(5, "Implied by the security policy")],
                    }
                ],
                "source_refs": [explicit_ref(0)],
            },
            {
                "screen_id": "dashboard",
                "name": "Dashboard",
                "source_refs": [explicit_ref(6)],
            },
        ],
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "submit-login",
                "condition": "Credentials are valid",
                "source_refs": [explicit_ref(4)],
            }
        ],
        "rules": [
            {
                "rule_id": "https-only",
                "description": "All pages are served over HTTPS",
                "source_refs": [explicit_ref(7)],
            }
        ],
        "source_refs": [],
    }


def canonical_flow() -> Flow:
    """`canonical_flow_data()` validated through the stored Flow contract."""
    return Flow.model_validate(canonical_flow_data())


# --- deliberately broken variants -------------------------------------------------


def _with_refs(path: tuple[str | int, ...], value: list[dict[str, Any]]) -> Flow:
    return Flow.model_validate(replaced(canonical_flow_data(), *path, "source_refs", value=value))


def flow_missing_refs(*path: str | int) -> Flow:
    """The flow with the claim at `path` left unsourced -> `missing_refs`."""
    return _with_refs(path or ("screens", 0, "elements", 1), [])


def flow_unknown_ref(*path: str | int, ordinal: int = 99) -> Flow:
    """The flow citing a canonical ID the project does not own -> `unknown_segment`."""
    return _with_refs(path or ("screens", 0, "elements", 1), [explicit_ref(ordinal)])


def flow_other_project_ref(*path: str | int) -> Flow:
    """The flow citing another document's real segment -> `unknown_segment`."""
    return _with_refs(path or ("screens", 0, "elements", 1), [explicit_ref(0, DOC_B)])


def flow_malformed_ref(*path: str | int, segment_id_value: str = "seg_bad") -> Flow:
    """The flow citing a non-canonical ID -> `malformed_segment_id`."""
    return _with_refs(path or ("screens", 0, "elements", 1), [malformed_ref(segment_id_value)])


def flow_inferred_without_reason(*path: str | int) -> Flow:
    """The flow inferring without justification -> `missing_inference_reason`."""
    return _with_refs(path or ("screens", 0, "rules", 0), [inferred_ref(5, None)])


# --- the ingested project, without a database --------------------------------------

#: Source text for `seg_7f3a91_0000` .. `seg_7f3a91_0007`, matching the claims
#: the canonical flow makes about them.
INGESTED_TEXTS = [
    "Login Screen",
    "The user enters their email address and their password.",
    "The password field is masked as the user types.",
    "Passwords must be at least eight characters long.",
    "The user clicks the Login button and the system validates the credentials.",
    "After five failed sign-in attempts the account is locked.",
    "On success the user is redirected to the Dashboard.",
    "Every page of the application is served over HTTPS.",
]


def ingested_segments(doc_short_id: str = DOC_A) -> list[SourceSegment]:
    """The project's segments as ingestion would have persisted them.

    Pure `app.schemas.SourceSegment` objects — no ORM row, no session. Segment
    3 carries a page and segment 5 a transcript timing, so renderers and
    services see the optional fields populated.
    """
    segments = []
    for ordinal, text in enumerate(INGESTED_TEXTS):
        payload: dict[str, Any] = {
            "segment_id": segment_id(ordinal, doc_short_id),
            "text": text,
            "source_type": "text",
            "ordinal": ordinal,
            "metadata": {},
        }
        if ordinal == 3:
            payload |= {"source_type": "pdf", "page": 4}
        if ordinal == 5:
            payload |= {
                "source_type": "transcript",
                "start_time": 20.0,
                "end_time": 35.0,
                "metadata": {"speaker": "Bob"},
            }
        segments.append(SourceSegment.model_validate(payload))
    return segments


# --- M4 review fixtures ------------------------------------------------------------
#
# Edits of `canonical_flow()`, for the ref non-regression rule: an item present
# in BOTH the parent and the edit may not lose source refs. Adding refs is
# allowed, a brand-new item may be unsourced, and deleting an item is a
# legitimate correction.
#
# Every builder returns a **schema-valid** Flow, so tests exercise the
# non-regression rule rather than tripping Flow's own cross-reference checks.
# Deletions therefore target items nothing else references.


def edit_dropping_inherited_ref(*path: str | int) -> Flow:
    """An item that survives the edit but loses its refs -> must be REJECTED.

    Traceability alone permits this under `human_edited` (missing_refs is
    exempt for humans), which is exactly why non-regression is needed.
    """
    return _with_refs(path or ("screens", 0, "elements", 0), [])


def parent_with_two_refs() -> Flow:
    """A parent whose `email` element cites two segments.

    Pairs with `edit_reducing_inherited_refs()`. Non-regression compares an
    edit against *its own parent*, so a reduction fixture only means anything
    alongside the parent it reduces from — `canonical_flow()` gives `email` a
    single ref, which nothing can reduce.
    """
    return _with_refs(("screens", 0, "elements", 0), [explicit_ref(1), explicit_ref(2)])


def edit_reducing_inherited_refs() -> Flow:
    """One of `parent_with_two_refs()`'s two refs removed -> must be REJECTED."""
    return _with_refs(("screens", 0, "elements", 0), [explicit_ref(1)])


def edit_adding_ref() -> Flow:
    """An extra ref on a surviving item -> ALLOWED."""
    return _with_refs(("screens", 0, "elements", 0), [explicit_ref(1), explicit_ref(2)])


def edit_adding_unsourced_screen() -> Flow:
    """A brand-new human-authored screen with no refs -> ALLOWED."""
    data = canonical_flow_data()
    data["screens"] = [
        *data["screens"],
        {"screen_id": "settings", "name": "Settings", "source_refs": []},
    ]
    return Flow.model_validate(data)


def edit_adding_unsourced_element() -> Flow:
    """A new element the reviewer added by hand -> ALLOWED."""
    data = canonical_flow_data()
    data = replaced(
        data,
        "screens",
        0,
        "elements",
        value=[
            *canonical_flow_data()["screens"][0]["elements"],
            {
                "element_id": "remember-me",
                "label": "Remember me",
                "element_type": "checkbox",
                "source_refs": [],
            },
        ],
    )
    return Flow.model_validate(data)


def edit_removing_a_rule() -> Flow:
    """Deleting the flow-level rule -> ALLOWED.

    `https-only` is referenced by nothing, so the result stays schema-valid.
    """
    return Flow.model_validate(replaced(canonical_flow_data(), "rules", value=[]))


def edit_renaming_a_screen() -> Flow:
    """A plain correction that touches no refs -> ALLOWED."""
    data = replaced(canonical_flow_data(), "screens", 0, "name", value="Sign in")
    return Flow.model_validate(data)


def edit_request_payload(flow: Flow, base_version_no: int = 1, **overrides: Any) -> dict[str, Any]:
    """Body for `POST /flow/versions`."""
    payload: dict[str, Any] = {
        "flow": flow.model_dump(mode="json"),
        "base_version_no": base_version_no,
    }
    return payload | overrides


def approval_payload(
    version_no: int = 1, action: str = "approved", **overrides: Any
) -> dict[str, Any]:
    """Body for `POST /flow/approvals`."""
    payload: dict[str, Any] = {
        "version_no": version_no,
        "action": action,
        "actor": "reviewer@example.com",
    }
    return payload | overrides


def without_stage_provenance(payload: Any) -> Any:
    """`payload` with every `asserted_by` list emptied, recursively.

    Stage provenance is stamped on every source reference by
    `FlowReconstructionService._validated_output`, so a persisted artifact
    records which stages asserted each citation. The hand-written fixtures here
    record none, and cannot: they were never produced by a run.

    So a fixture comparison means "equal apart from that history". Each test
    that uses this asserts the history separately, rather than tolerating its
    absence — the point is that provenance is present *and* that nothing else
    about the artifact changed.
    """
    if isinstance(payload, list):
        return [without_stage_provenance(item) for item in payload]
    if isinstance(payload, dict):
        return {
            key: ([] if key == "asserted_by" else without_stage_provenance(value))
            for key, value in payload.items()
        }
    return payload
