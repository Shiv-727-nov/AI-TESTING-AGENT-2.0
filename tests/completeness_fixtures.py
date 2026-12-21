"""Walkthrough evidence for the M3 completeness tests.

Reproduces the real 14-segment capture behind the observed failure: three
screen observations, nine recorded interactions and two navigations, one of
each attributed to the interaction that caused it.

**The segments are built by the real pipeline**, not hand-written: the capture
goes through `WalkthroughAdapter.normalize` and `segment_document`, exactly as
ingestion would, and only the canonical ID is minted here. That is deliberate.
`app.flow.completeness` reads metadata keys it mirrors rather than imports, so
deriving the fixture from the adapter is what makes a drift between the two
fail a test instead of silently disabling the guard.

No Playwright, no browser, no provider, no database.
"""

import uuid
from collections.abc import Iterable, Mapping
from typing import Any

from app.core.ids import make_segment_id
from app.flow.completeness import SourceEvidence, primary_host_of
from app.flow.screen_binding import bind_screens
from app.ingestion.adapters.walkthrough import WalkthroughAdapter
from app.ingestion.base import RawInput
from app.ingestion.segmentation import segment_document
from app.schemas.source import SourceSegment
from tests.walkthrough_fixtures import capture_bytes

#: The document the derived segments belong to. Its short ID is what
#: `segment_id()` below reproduces.
DOCUMENT_ID = uuid.UUID("5c4d3e2f-1a0b-4c5d-8e9f-0a1b2c3d4e5f")

LOGIN_URL = "https://shop.test/login"
DASHBOARD_URL = "https://shop.test/dashboard"

#: Screen keys the capture records, in the recorder's own namespace.
LOGIN_KEY = "login"
DASHBOARD_KEY = "dashboard"


def full_capture_data() -> dict[str, Any]:
    """The 14-observation capture: sign in, use the dashboard, sign out.

    Longer than `tests.walkthrough_fixtures.capture_data`, which covers one
    half of a round trip. This one adds the return journey, so both navigation
    kinds are present and the login screen is observed twice — the exact shape
    the real capture had.
    """
    return {
        "capture_version": 1,
        "start_url": LOGIN_URL,
        "metadata": {"recorded_by": "fixture", "recorder": "playwright-chromium"},
        "observations": [
            {
                "index": 0,
                "kind": "screen",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "title": "Sign in",
                "headings": ["Sign in"],
                "controls": [
                    {"role": "textbox", "name": "Email", "input_type": "email", "required": True},
                    {
                        "role": "textbox",
                        "name": "Password",
                        "input_type": "password",
                        "required": True,
                    },
                    {"role": "button", "name": "Log in"},
                ],
                "links": [{"name": "Forgot password", "href": "/reset"}],
                "text": "Sign in to your account to continue.",
            },
            {
                "index": 1,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "action": "click",
                "target": {"role": "textbox", "name": "Email"},
            },
            {
                "index": 2,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "action": "fill",
                "target": {"role": "textbox", "name": "Email"},
            },
            {
                "index": 3,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "action": "click",
                "target": {"role": "textbox", "name": "Password"},
            },
            {
                "index": 4,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "action": "fill",
                "target": {"role": "textbox", "name": "Password"},
            },
            {
                "index": 5,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "action": "click",
                "target": {"role": "button", "name": "Log in"},
            },
            {
                "index": 6,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "action": "submit",
                "target": {"role": "form", "name": "Email Password Log in"},
            },
            {
                "index": 7,
                "kind": "navigation",
                "from_url": LOGIN_URL,
                "to_url": DASHBOARD_URL,
                "from_screen_key": LOGIN_KEY,
                "to_screen_key": DASHBOARD_KEY,
                "trigger_index": 6,
            },
            {
                "index": 8,
                "kind": "screen",
                "url": DASHBOARD_URL,
                "screen_key": DASHBOARD_KEY,
                "title": "Dashboard",
                "headings": ["Dashboard", "Account", "Projects"],
                "controls": [{"role": "button", "name": "Log out"}],
                "links": [],
                "text": "Your account information is shown below.",
            },
            {
                "index": 9,
                "kind": "action",
                "url": DASHBOARD_URL,
                "screen_key": DASHBOARD_KEY,
                "action": "click",
                "target": {"role": "button", "name": "Log out"},
            },
            {
                "index": 10,
                "kind": "navigation",
                "from_url": DASHBOARD_URL,
                "to_url": LOGIN_URL,
                "from_screen_key": DASHBOARD_KEY,
                "to_screen_key": LOGIN_KEY,
                "trigger_index": 9,
            },
            {
                "index": 11,
                "kind": "screen",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "title": "Sign in",
                "headings": ["Sign in"],
                "controls": [
                    {"role": "textbox", "name": "Email", "input_type": "email", "required": True},
                    {
                        "role": "textbox",
                        "name": "Password",
                        "input_type": "password",
                        "required": True,
                    },
                    {"role": "button", "name": "Log in"},
                ],
                "links": [{"name": "Forgot password", "href": "/reset"}],
                "text": "Sign in to your account to continue.",
            },
            {
                "index": 12,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "action": "click",
                "target": {"role": "button", "name": "Log in"},
            },
            {
                "index": 13,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": LOGIN_KEY,
                "action": "submit",
                "target": {"role": "form", "name": "Email Password Log in"},
            },
        ],
    }


def redirect_capture_data() -> dict[str, Any]:
    """A capture whose single navigation has no recorded trigger.

    The automatic-redirect case: a movement the recorder saw but could not
    attribute to an interaction, so a null `action_id` is the honest answer.
    """
    data = full_capture_data()
    observations = [o for o in data["observations"] if o["index"] in (0, 1, 2, 7)]
    # Back to the screen it started on — a session-expiry redirect — so the
    # capture stays self-consistent: every screen an edge names was observed.
    observations[-1] = {
        **observations[-1],
        "to_url": LOGIN_URL,
        "to_screen_key": LOGIN_KEY,
        "trigger_index": None,
    }
    data["observations"] = [{**o, "index": i} for i, o in enumerate(observations)]
    return data


def segments_from(
    data: dict[str, Any], document_id: uuid.UUID = DOCUMENT_ID
) -> list[SourceSegment]:
    """Run a capture through the real adapter and segmenter.

    One segment per observation, carrying the metadata
    `app.ingestion.walkthrough.observation_metadata` writes — which is the
    evidence `app.flow.completeness` reads.
    """
    document = WalkthroughAdapter().normalize(
        RawInput(name="login.walkthrough.json", content=capture_bytes(data))
    )
    return [
        SourceSegment.model_validate(
            {
                "segment_id": make_segment_id(document_id, draft.ordinal),
                "text": draft.text,
                "source_type": draft.source_type.value,
                "ordinal": draft.ordinal,
                "page": draft.page,
                "start_time": draft.start_time,
                "end_time": draft.end_time,
                "metadata": draft.metadata,
            }
        )
        for draft in segment_document(document)
    ]


def walkthrough_segments() -> list[SourceSegment]:
    """The 14 segments of the full capture."""
    return segments_from(full_capture_data())


def redirect_segments() -> list[SourceSegment]:
    """The 4 segments of the untriggered-navigation capture."""
    return segments_from(redirect_capture_data())


def segment_id(ordinal: int, document_id: uuid.UUID = DOCUMENT_ID) -> str:
    """The canonical ID of one derived segment, for building citations."""
    return make_segment_id(document_id, ordinal)


def ref(ordinal: int) -> dict[str, Any]:
    """An explicit citation of one derived segment."""
    return {"segment_id": segment_id(ordinal), "confidence": "explicit"}


# --- flows over that evidence -------------------------------------------------
#
# Written as data so a test can take a correct draft and remove exactly one
# thing. Ordinals map to the capture above: 0 the login screen, 1-6 its
# interactions, 7 the navigation to the dashboard, 8 the dashboard screen, 9
# its log-out click, 10 the navigation back.


def complete_draft_data() -> dict[str, Any]:
    """A stage-1 draft that represents every recorded observation."""
    return {
        "schema_version": 1,
        "name": "Sign in and sign out",
        "entry_screen_id": "login",
        "screens": [
            {
                "screen_id": "login",
                "name": "Sign in",
                "source_refs": [ref(0)],
                "elements": [
                    {
                        "element_id": "email",
                        "label": "Email",
                        "element_type": "text_input",
                        "required": True,
                        "source_refs": [ref(0)],
                    },
                    {
                        "element_id": "password",
                        "label": "Password",
                        "element_type": "password_input",
                        "required": True,
                        "source_refs": [ref(0)],
                    },
                    {
                        "element_id": "log-in",
                        "label": "Log in",
                        "element_type": "button",
                        "source_refs": [ref(0)],
                    },
                ],
                "actions": [
                    {
                        "action_id": "enter-email",
                        "description": "The user fills in the Email textbox",
                        "element_id": "email",
                        "source_refs": [ref(1), ref(2)],
                    },
                    {
                        "action_id": "enter-password",
                        "description": "The user fills in the Password textbox",
                        "element_id": "password",
                        "source_refs": [ref(3), ref(4)],
                    },
                    {
                        "action_id": "submit-login",
                        "description": "The user submits the sign-in form",
                        "element_id": "log-in",
                        # 12 and 13 are the same interaction observed again on
                        # the second visit: one semantic action, every ref kept.
                        "source_refs": [ref(5), ref(6), ref(12), ref(13)],
                    },
                ],
                "rules": [],
            },
            {
                "screen_id": "dashboard",
                "name": "Dashboard",
                "source_refs": [ref(8)],
                "elements": [
                    {
                        "element_id": "log-out",
                        "label": "Log out",
                        "element_type": "button",
                        "source_refs": [ref(8)],
                    }
                ],
                "actions": [
                    {
                        "action_id": "log-out",
                        "description": "The user clicks the Log out button",
                        "element_id": "log-out",
                        "source_refs": [ref(9)],
                    }
                ],
                "rules": [],
            },
        ],
        "rules": [],
        "source_refs": [ref(0)],
    }


def complete_navigation_data() -> dict[str, Any]:
    """Stage 2's output: both recorded movements, each naming its trigger."""
    return {
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "submit-login",
                "source_refs": [ref(7)],
            },
            {
                "from_screen_id": "dashboard",
                "to_screen_id": "login",
                "action_id": "log-out",
                "source_refs": [ref(10)],
            },
        ]
    }


def draft_dropping_interaction(ordinal: int) -> dict[str, Any]:
    """The complete draft with one recorded interaction's citation removed.

    The action itself may survive — what is lost is the reference, which is
    exactly the difference between merging an observation and dropping it.
    """
    data = complete_draft_data()
    target = segment_id(ordinal)
    for screen in data["screens"]:
        for action in screen["actions"]:
            kept = [item for item in action["source_refs"] if item["segment_id"] != target]
            # An action with no refs at all would be rejected by traceability,
            # and deleting it would break any edge naming it — neither is the
            # failure under test. Fall back to the screen's own citation, which
            # is what a model sourcing the action from the screen listing would
            # have written.
            action["source_refs"] = kept or list(screen["source_refs"])
    return data


def draft_dropping_control(label: str) -> dict[str, Any]:
    """The complete draft with the element carrying `label` removed."""
    data = complete_draft_data()
    for screen in data["screens"]:
        removed = [element for element in screen["elements"] if element["label"] == label]
        screen["elements"] = [
            element for element in screen["elements"] if element["label"] != label
        ]
        gone = {element["element_id"] for element in removed}
        for action in screen["actions"]:
            if action.get("element_id") in gone:
                action["element_id"] = None
    return data


def navigation_dropping_edge(index: int) -> dict[str, Any]:
    """Stage 2's output with one recorded movement left out entirely."""
    data = complete_navigation_data()
    data["navigation"] = [
        edge for position, edge in enumerate(data["navigation"]) if position != index
    ]
    return data


def navigation_naming_the_wrong_action() -> dict[str, Any]:
    """Both edges name a real action that does not cite their trigger.

    Distinct from a null `action_id`: the reference resolves, `Flow` accepts it,
    and only the recorded trigger reveals it is the wrong cause.
    """
    data = complete_navigation_data()
    data["navigation"][0]["action_id"] = "enter-email"
    data["navigation"][1]["action_id"] = "log-out"
    data["navigation"][1]["from_screen_id"] = "dashboard"
    return data


def merged_draft_data() -> dict[str, Any]:
    """One action per screen, absorbing every interaction recorded on it.

    The merge the guard must accept: far fewer actions than observations, with
    no reference lost.
    """
    data = complete_draft_data()
    data["screens"][0]["actions"] = [
        {
            "action_id": "sign-in",
            "description": "The user enters their credentials and submits the form",
            "element_id": "log-in",
            "source_refs": [ref(i) for i in (1, 2, 3, 4, 5, 6, 12, 13)],
        }
    ]
    data["screens"][1]["actions"] = [
        {
            "action_id": "sign-out",
            "description": "The user signs out",
            "element_id": "log-out",
            "source_refs": [ref(9)],
        }
    ]
    return data


def merged_navigation_data() -> dict[str, Any]:
    """Navigation naming the merged actions, which still cite the triggers."""
    data = complete_navigation_data()
    data["navigation"][0]["action_id"] = "sign-in"
    data["navigation"][1]["action_id"] = "sign-out"
    return data


def observed_failure_draft_data() -> dict[str, Any]:
    """The draft the real run produced: screens only, no elements, no actions.

    Traceability-clean by construction — every screen cites a real segment —
    which is precisely why traceability could not catch it.
    """
    data = complete_draft_data()
    for screen in data["screens"]:
        screen["elements"] = []
        screen["actions"] = []
    data["screens"][0]["rules"] = [
        {
            "rule_id": "credentials-required",
            "description": "A user must sign in before reaching the dashboard",
            "source_refs": [ref(7)],
        }
    ]
    return data


def observed_failure_navigation_data() -> dict[str, Any]:
    """The navigation the real run produced: both edges null-triggered."""
    data = complete_navigation_data()
    for edge in data["navigation"]:
        edge["action_id"] = None
    return data


# --- navigation: the reported defect, and the case it must not catch -----------


def real_counterexample() -> tuple[dict[str, Any], dict[str, Any]]:
    """Three edges for two recorded movements, as a real run produced.

    Two edges cite the same navigation observation, and the first names an action
    that is not the recorder's trigger for it. Everything else about the flow is
    correct, which is why coverage alone accepted it.
    """
    data = complete_draft_data()
    # The action the bad edge names: real, cited, and not the trigger.
    data["screens"][0]["actions"].append(
        {
            "action_id": "click-log-in",
            "description": "The user clicks the Log in button",
            "element_id": "log-in",
            "source_refs": [ref(5)],
        }
    )
    navigation = {
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "click-log-in",
                "source_refs": [ref(7)],
            },
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "submit-login",
                "source_refs": [ref(7)],
            },
            {
                "from_screen_id": "dashboard",
                "to_screen_id": "login",
                "action_id": "log-out",
                "source_refs": [ref(10)],
            },
        ]
    }
    return data, navigation


def navigation_with_an_invented_edge() -> dict[str, Any]:
    """A fourth edge assembled from an interaction, not from a movement."""
    data = complete_navigation_data()
    data["navigation"].append(
        {
            "from_screen_id": "login",
            "to_screen_id": "dashboard",
            "action_id": "submit-login",
            "source_refs": [ref(6)],
        }
    )
    return data


def repeated_navigation_capture_data() -> dict[str, Any]:
    """The capture with a second, separately recorded login -> dashboard move.

    The user signs in again at the end, and the recorder logs that movement as
    its own observation. Two movements between the same pair of screens, each
    with its own evidence — which must stay representable as two edges.
    """
    data = full_capture_data()
    data["observations"].append(
        {
            "index": len(data["observations"]),
            "kind": "navigation",
            "from_url": LOGIN_URL,
            "to_url": DASHBOARD_URL,
            "from_screen_key": LOGIN_KEY,
            "to_screen_key": DASHBOARD_KEY,
            "trigger_index": 13,
        }
    )
    return data


def repeated_navigation_segments() -> list[SourceSegment]:
    """15 segments: the full capture plus a second recorded sign-in movement."""
    return segments_from(repeated_navigation_capture_data())


def repeated_navigation_data() -> dict[str, Any]:
    """One edge per recorded movement, two of them identical in shape.

    Edges 0 and 2 share `from`, `to` and `action_id`; only their cited evidence
    differs. Identity is the evidence, so both are legitimate.
    """
    data = complete_navigation_data()
    data["navigation"].append(
        {
            "from_screen_id": "login",
            "to_screen_id": "dashboard",
            "action_id": "submit-login",
            "source_refs": [ref(14)],
        }
    )
    return data


# --- a recorded key that differs from the readable name -------------------------
#
# The shape of the real defect: the recorder keys a screen by its URL path, the
# model gives it a readable name, and reconciling the two is a genuine inference
# — which must not reach the confidence of the interactions on that screen.

#: Deliberately unlike the screen's title, as a URL-derived key usually is.
PATH_KEY = "dashboard.html"


def path_keyed_capture_data() -> dict[str, Any]:
    """The full capture, with the dashboard keyed the way a URL would key it."""
    data = full_capture_data()
    for observation in data["observations"]:
        if observation.get("screen_key") == DASHBOARD_KEY:
            observation["screen_key"] = PATH_KEY
        if observation.get("to_screen_key") == DASHBOARD_KEY:
            observation["to_screen_key"] = PATH_KEY
        if observation.get("from_screen_key") == DASHBOARD_KEY:
            observation["from_screen_key"] = PATH_KEY
    return data


def path_keyed_segments() -> list[SourceSegment]:
    """Segments whose dashboard observations are keyed `dashboard.html`."""
    return segments_from(path_keyed_capture_data())


def normalized_name_draft_data(*, interaction_confidence: str = "explicit") -> dict[str, Any]:
    """A draft that renames the path-keyed screen and cites it honestly.

    The screen's own citation of the interaction segment is `inferred` with a
    reason — reconciling `dashboard.html` with "Dashboard" is a real inference,
    and that stays legal. `interaction_confidence` is what the *action* uses, so
    a test can flip only the thing under test.
    """
    data = complete_draft_data()
    dashboard = data["screens"][1]
    dashboard["name"] = "Dashboard"
    # Exactly what the real run wrote on the screen claim.
    dashboard["source_refs"] = [
        ref(8),
        {
            "segment_id": segment_id(9),
            "confidence": "inferred",
            "inference_reason": (
                "The interaction log refers to the 'Dashboard' screen by its path key."
            ),
        },
    ]
    action = dashboard["actions"][0]
    if interaction_confidence == "explicit":
        action["source_refs"] = [ref(9)]
    else:
        action["source_refs"] = [
            {
                "segment_id": segment_id(9),
                "confidence": interaction_confidence,
                "inference_reason": (
                    "The interaction log refers to the 'Dashboard' screen by its path key."
                ),
            }
        ]
    return data


# --- a faithful answer for any capture ----------------------------------------


def _slug(*parts: str) -> str:
    """An `Identifier`-safe slug, e.g. "textbox-email"."""
    joined = "-".join(part.strip().lower() for part in parts if part.strip())
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in joined)
    trimmed = cleaned.strip("-") or "item"
    return trimmed[:64]


def _metadata_of(segment: Any) -> dict[str, Any]:
    """The observation metadata, whether this is a schema segment or an ORM row.

    `SourceSegment` (the contract) exposes `metadata`; the ORM model exposes
    `metadata_`, because `metadata` is taken by SQLAlchemy. Accepting both lets
    one builder serve the pure tests and the database-backed pipeline test.
    """
    found = getattr(segment, "metadata", None)
    if not isinstance(found, dict):
        found = getattr(segment, "metadata_", None)
    return found if isinstance(found, dict) else {}


class _Observed:
    """One segment as `SourceEvidence.from_segments` needs to read it.

    `from_segments` reads `segment.metadata`, which on an ORM row is
    SQLAlchemy's own `MetaData` object rather than the observation dict - so
    handing it ORM rows yields evidence with *no observations at all*, silently.
    `_metadata_of` already normalises both shapes for this module; this carries
    that normalisation across to the evidence, so a builder can derive the
    screen set from `SourceEvidence` (one rule, shared with production) whether
    it was handed schema segments or database rows.
    """

    def __init__(self, segment: Any) -> None:
        self.segment_id = getattr(segment, "segment_id", "")
        self.text = getattr(segment, "text", "") or ""
        self.metadata = _metadata_of(segment)


def _evidence_of(
    segments: list[Any],
    known: Mapping[str, Iterable[str]] | None = None,
    owned: Iterable[str] | None = None,
) -> SourceEvidence:
    """The capture's evidence, for schema segments or ORM rows alike.

    `known` and `owned` mirror `SourceEvidence.from_segments`: a builder
    standing in for one batch of a divided capture has to be given the whole
    capture's screen identities and told which of them this batch answers for,
    or it will either miss a screen the batch owns but holds no segment for, or
    declare one another batch is already answering for.
    """
    observed = [_Observed(segment) for segment in segments]
    return SourceEvidence.from_segments(
        observed,
        primary_host=primary_host_of(observed),
        known_screens=known,
        owned_screens=owned,
    )


def covering_responses(segments: list[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive stage-1 and stage-2 responses that represent every observation.

    A stand-in for a model that read the capture properly: one screen per
    recorded screen key, one element per recorded control, one action per
    recorded interaction, one edge per recorded movement naming its trigger.
    Driven entirely by the observation metadata, so it works for any capture and
    hardcodes no control or screen name.

    Test-side only. Production code never derives a flow from segments — see
    `app.flow.completeness`, which rejects but never fabricates.
    """
    screens: dict[str, dict[str, Any]] = {}
    elements_seen: dict[str, set[str]] = {}
    action_for_segment: dict[str, tuple[str, str]] = {}
    navigations: list[dict[str, Any]] = []
    by_index: dict[int, str] = {}

    for segment in segments:
        index = _metadata_of(segment).get("observation_index")
        if isinstance(index, int):
            by_index[index] = segment.segment_id

    def screen_of(screen_key: str) -> dict[str, Any]:
        if screen_key not in screens:
            screens[screen_key] = {
                "screen_id": _slug(screen_key),
                "name": screen_key,
                "elements": [],
                "actions": [],
                "rules": [],
                "source_refs": [],
            }
            elements_seen[screen_key] = set()
        return screens[screen_key]

    def cite(segment_id: str) -> dict[str, str]:
        return {"segment_id": segment_id, "confidence": "explicit"}

    # **The screen set is the evidence's, not a fourth derivation of it.**
    # This used to create screens only as `screen` and `action` observations
    # were met, which left out a screen the walkthrough merely passed
    # *through* - so `known` below had no id for one end of a recorded
    # movement and the edge was silently not emitted, making a faithful
    # reconstruction look incomplete. Pre-creating every screen the evidence
    # knows keeps the builder and the pipeline agreeing about what exists.
    evidence = _evidence_of(segments)
    for screen_key in evidence.screens:
        screen_of(screen_key)

    for segment in segments:
        metadata = _metadata_of(segment)
        kind = metadata.get("observation_kind")
        screen_key = metadata.get("screen_key")
        if not isinstance(screen_key, str):
            continue

        if kind == "screen":
            screen = screen_of(screen_key)
            screen["source_refs"].append(cite(segment.segment_id))
            for control in metadata.get("controls", []):
                element_id = _slug(control["role"], control["name"])
                if element_id in elements_seen[screen_key]:
                    continue
                elements_seen[screen_key].add(element_id)
                screen["elements"].append(
                    {
                        "element_id": element_id,
                        "label": control["name"],
                        "element_type": control["role"],
                        "source_refs": [cite(segment.segment_id)],
                    }
                )
        elif kind == "action":
            screen = screen_of(screen_key)
            action_id = _slug(metadata.get("action", "act"), str(segment.ordinal))
            target = _slug(metadata.get("target_role", ""), metadata.get("target_name", ""))
            screen["actions"].append(
                {
                    "action_id": action_id,
                    "description": f"Recorded interaction {segment.ordinal}",
                    "element_id": target if target in elements_seen[screen_key] else None,
                    "source_refs": [cite(segment.segment_id)],
                }
            )
            action_for_segment[segment.segment_id] = (screen["screen_id"], action_id)
        elif kind == "navigation":
            navigations.append(
                {
                    "segment_id": segment.segment_id,
                    "from_screen_key": metadata.get("from_screen_key"),
                    "to_screen_key": screen_key,
                    "trigger": by_index.get(metadata.get("trigger_index"))
                    if isinstance(metadata.get("trigger_index"), int)
                    else None,
                }
            )

    # A screen with no observation of its own - passed through, or acted on
    # before it was ever described - still has to cite something. Its evidence
    # is whatever the capture recorded about it, which is what
    # `app.flow.screen_refs` would recover for it.
    for screen_key, screen in screens.items():
        if not screen["source_refs"]:
            screen["source_refs"] = [cite(min(evidence.screens[screen_key]))]

    ordered = list(screens.values())
    draft = {
        "schema_version": 1,
        "name": "Reconstructed from the recorded walkthrough",
        "entry_screen_id": ordered[0]["screen_id"] if ordered else None,
        "screens": ordered,
        "rules": [],
        "source_refs": [cite(segments[0].segment_id)],
    }

    edges = []
    known = {key: screen["screen_id"] for key, screen in screens.items()}
    for entry in navigations:
        from_id = known.get(entry["from_screen_key"])
        to_id = known.get(entry["to_screen_key"])
        if from_id is None or to_id is None:
            continue
        trigger = entry["trigger"]
        resolved = action_for_segment.get(trigger) if trigger else None
        edges.append(
            {
                "from_screen_id": from_id,
                "to_screen_id": to_id,
                # Only an action on this edge's own from-screen is legal.
                "action_id": resolved[1] if resolved and resolved[0] == from_id else None,
                "source_refs": [cite(entry["segment_id"])],
            }
        )
    return draft, {"navigation": edges}


def has_recorded_observations(segments: list[Any]) -> bool:
    """Whether these segments came from a recorded walkthrough."""
    return any(_metadata_of(segment).get("observation_kind") for segment in segments)


# --- a capture the size of the run that hit the provider limit ----------------
#
# The real 219-segment walkthrough behind the `400 INVALID_ARGUMENT` is a local
# file, not a fixture, so its *shape* is reproduced here instead: 40 screen
# visits over 15 distinct keys, 140 interactions and 39 navigations. Three keys
# are visited without a single control or interaction, which is what made the
# old positional schema repeat one `$ref` across several slots — the case a
# two-screen fixture cannot reach.

#: The walk, one entry per screen visit. Repeats are real repeat visits, as in
#: the capture this reproduces, so several observations evidence one screen.
LONG_CAPTURE_VISITS: tuple[str, ...] = (
    ("home",) * 10
    + ("add_remove_elements", "checkboxes", "dropdown")
    + ("dynamic_controls",) * 3
    + ("dynamic_loading",) * 4
    + ("dynamic_loading/{id}",) * 3
    + ("disappearing_elements",) * 5
    + ("contact-us", "portfolio", "gallery", "inputs")
    + ("jqueryui/menu",) * 5
    + ("jqueryui",) * 2
    + ("forgot_password",)
)

#: Key -> controls the screen observation lists. Everything else lists none.
LONG_CAPTURE_CONTROLS: dict[str, int] = {
    "add_remove_elements": 1,
    "dynamic_controls": 2,
    "dynamic_loading/{id}": 1,
    "forgot_password": 2,
}

#: Keys visited with nothing recorded on them, which must keep no floor.
LONG_CAPTURE_SILENT = frozenset({"contact-us", "portfolio", "gallery"})

#: Interactions the capture records, matching the real one.
LONG_CAPTURE_INTERACTIONS = 140


def _long_capture_action_counts() -> list[int]:
    """Interactions per visit, summing to `LONG_CAPTURE_INTERACTIONS`.

    Every visit that is not silent starts at one, so each of those keys keeps a
    recorded interaction, and the remainder is spread round-robin. Deterministic:
    the same walk always yields the same counts, and so the same segment IDs.
    """
    counts = [0 if key in LONG_CAPTURE_SILENT else 1 for key in LONG_CAPTURE_VISITS]
    position = 0
    while sum(counts) < LONG_CAPTURE_INTERACTIONS:
        if LONG_CAPTURE_VISITS[position % len(counts)] not in LONG_CAPTURE_SILENT:
            counts[position % len(counts)] += 1
        position += 1
    return counts


def long_capture_data() -> dict[str, Any]:
    """The 219-observation capture, built by the same rules as the small one.

    Each visit is a screen observation, then its interactions, then a navigation
    to the next visit — attributed to the interaction that caused it, or to
    nothing when the screen recorded none, which is the automatic-redirect case
    a silent screen legitimately produces.
    """
    observations: list[dict[str, Any]] = []
    counts = _long_capture_action_counts()

    def url(key: str) -> str:
        return f"https://the-internet.test/{key}"

    for position, key in enumerate(LONG_CAPTURE_VISITS):
        named = [
            {"role": "textbox" if index % 2 else "button", "name": f"{key} control {index}"}
            for index in range(LONG_CAPTURE_CONTROLS.get(key, 0))
        ]
        observations.append(
            {
                "index": len(observations),
                "kind": "screen",
                "url": url(key),
                "screen_key": key,
                "title": key.replace("_", " ").title(),
                "headings": [key],
                "controls": named,
                "links": [],
                "text": f"The {key} example page.",
            }
        )
        trigger: int | None = None
        for index in range(counts[position]):
            trigger = len(observations)
            observations.append(
                {
                    "index": trigger,
                    "kind": "action",
                    "url": url(key),
                    "screen_key": key,
                    # Targets a listed control where the screen has one, so its
                    # evidence widens exactly as the real capture's did.
                    "target": named[index % len(named)]
                    if named
                    else {"role": "link", "name": f"{key} link {index}"},
                    "action": "click",
                }
            )
        if position + 1 < len(LONG_CAPTURE_VISITS):
            observations.append(
                {
                    "index": len(observations),
                    "kind": "navigation",
                    "from_url": url(key),
                    "to_url": url(LONG_CAPTURE_VISITS[position + 1]),
                    "from_screen_key": key,
                    "to_screen_key": LONG_CAPTURE_VISITS[position + 1],
                    "trigger_index": trigger,
                }
            )

    return {
        "capture_version": 1,
        "start_url": url(LONG_CAPTURE_VISITS[0]),
        "metadata": {"recorded_by": "fixture", "recorder": "playwright-chromium"},
        "observations": observations,
    }


def long_walkthrough_segments() -> list[SourceSegment]:
    """The 219 segments of the large capture."""
    return segments_from(long_capture_data())


# --- the 219-observation failure, as data ------------------------------------
#
# The real run returned screens and elements and no usable actions: 6 of 6
# recorded controls represented, 0 of 140 recorded interactions cited. Both
# drafts are derived from the capture's own metadata, like `covering_responses`
# and for the same reason — a fixture built out of `SourceEvidence` would agree
# with that module even when it is wrong.


def _screens_and_elements(
    segments: list[Any],
    owned: Iterable[str] | None = None,
    known: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """One screen per recorded screen key, carrying an element per listed control.

    **The screen set comes from `SourceEvidence`, not from a second rule here.**
    This used to iterate `observation_kind == "screen"` itself, which is the
    blind spot the production code had: a screen the capture *acted on* without
    ever describing was absent from both, so every fixture in this module was
    incapable of expressing the shape a real recorder produces when the
    operator clicks before the opening poll. Seventy-seven evidence-conservation
    tests passed while that exact capture failed in the application.

    Deriving the set from the evidence means a fixture cannot disagree with the
    pipeline about which screens exist. For a capture that describes every
    screen this is byte-identical to what it built before.
    """
    evidence = _evidence_of(segments, known)
    # **A batch declares only the screens it owns.** Without this a batch that
    # merely *navigates* to a screen another batch describes would declare it
    # too, and the combined draft would carry duplicate `screen_id`s - the
    # fixture reproducing the exact mistake `SourceEvidence.owned_screens`
    # exists to prevent on the production side.
    permitted = frozenset(owned) if owned is not None else None
    screens: dict[str, dict[str, Any]] = {}
    seen: dict[str, set[str]] = {}

    for screen_key, evidencing in evidence.screens.items():
        if permitted is not None and screen_key not in permitted:
            continue
        # Whatever the evidence says grounds this screen: its own observations
        # where it has them, and otherwise the interactions recorded on it.
        first = min(evidencing)
        screens[screen_key] = {
            "screen_id": _slug(screen_key),
            "name": screen_key,
            "elements": [],
            "actions": [],
            "source_refs": [{"segment_id": first, "confidence": "explicit"}],
        }
        seen[screen_key] = set()

    for segment in segments:
        metadata = _metadata_of(segment)
        if metadata.get("observation_kind") != "screen":
            continue
        screen_key = metadata.get("screen_key")
        if not isinstance(screen_key, str) or screen_key not in screens:
            continue
        screen = screens[screen_key]
        for control in metadata.get("controls", []) or []:
            element_id = _slug(control["role"], control["name"])
            if element_id in seen[screen_key]:
                continue
            seen[screen_key].add(element_id)
            screen["elements"].append(
                {
                    "element_id": element_id,
                    "label": control["name"],
                    "element_type": control["role"],
                    "source_refs": [{"segment_id": segment.segment_id, "confidence": "explicit"}],
                }
            )
    return screens


def _draft_around(screens: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ordered = list(screens.values())
    return {
        "schema_version": 1,
        "name": "The Internet examples",
        "entry_screen_id": ordered[0]["screen_id"],
        "screens": ordered,
        "source_refs": list(ordered[0]["source_refs"]),
    }


def screens_only_draft_data(segments: list[Any]) -> dict[str, Any]:
    """The draft the 219-observation run produced: no action, anywhere.

    Every screen present and every recorded control represented, so
    `unrepresented_control` stays silent and `unrepresented_action` fires once
    per recorded interaction — the exact shape of the reported `error_details`.
    """
    return _draft_around(_screens_and_elements(segments))


def merged_actions_draft_data(
    segments: list[Any],
    owned: Iterable[str] | None = None,
    known: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, Any]:
    """The same flow answered the way the stage-1 prompt now asks for it.

    One action per screen, absorbing every interaction recorded there and citing
    all of them. Deliberately *not* one action per interaction: merging is
    legitimate, it is what keeps a 140-interaction answer affordable inside the
    output budget, and what completeness scores is the citations rather than the
    count.
    """
    screens = _screens_and_elements(segments, owned, known)
    recorded: dict[str, list[str]] = {}
    for segment in segments:
        metadata = _metadata_of(segment)
        if metadata.get("observation_kind") != "action":
            continue
        screen_key = metadata.get("screen_key")
        if isinstance(screen_key, str) and screen_key in screens:
            recorded.setdefault(screen_key, []).append(segment.segment_id)

    for screen_key, segment_ids in recorded.items():
        screens[screen_key]["actions"] = [
            {
                "action_id": _slug("use", screen_key),
                "description": f"The user works through the {screen_key} screen",
                "source_refs": [
                    {"segment_id": segment_id, "confidence": "explicit"}
                    for segment_id in segment_ids
                ],
            }
        ]
    return _draft_around(screens)


def merged_actions_navigation_data(segments: list[Any]) -> dict[str, Any]:
    """Stage-2 output naming the merged actions of `merged_actions_draft_data`.

    One edge per recorded movement. The trigger resolves to the merged action on
    the edge's own from-screen, which cites every interaction on that screen and
    so cites the trigger — the case `_names_the_trigger` is there to allow.
    """
    by_index: dict[int, dict[str, Any]] = {}
    for segment in segments:
        metadata = _metadata_of(segment)
        index = metadata.get("observation_index")
        if isinstance(index, int):
            by_index[index] = {"segment_id": segment.segment_id, "metadata": metadata}

    edges: list[dict[str, Any]] = []
    for segment in segments:
        metadata = _metadata_of(segment)
        if metadata.get("observation_kind") != "navigation":
            continue
        # A navigation segment's own `screen_key` is where it arrived, as
        # `covering_responses` reads it; the origin is `from_screen_key`.
        from_key = metadata.get("from_screen_key")
        to_key = metadata.get("screen_key")
        if not isinstance(from_key, str) or not isinstance(to_key, str):
            continue

        trigger = by_index.get(metadata.get("trigger_index"))
        triggered_on = trigger["metadata"].get("screen_key") if trigger else None
        edges.append(
            {
                "from_screen_id": _slug(from_key),
                "to_screen_id": _slug(to_key),
                # Only an action on this edge's own from-screen is legal.
                "action_id": _slug("use", from_key) if triggered_on == from_key else None,
                "source_refs": [{"segment_id": segment.segment_id, "confidence": "explicit"}],
            }
        )
    return {"navigation": edges}


def miscited_actions_draft_data(segments: list[Any]) -> dict[str, Any]:
    """Actions that exist and cite *the screen* rather than the interactions.

    The second shape consistent with "140 unrepresented": the model did declare
    actions, and every `source_ref` names the screen observation it read them
    off. Parses, satisfies traceability — every ID is real and in scope — and
    leaves every recorded interaction uncited, which only completeness notices.

    Kept alongside `screens_only_draft_data` because the two look identical in
    `error_details` and call for different fixes, so a diagnosis has to be able
    to tell them apart.
    """
    screens = _screens_and_elements(segments)
    on_screen: dict[str, bool] = {}
    for segment in segments:
        metadata = _metadata_of(segment)
        if metadata.get("observation_kind") != "action":
            continue
        screen_key = metadata.get("screen_key")
        if isinstance(screen_key, str) and screen_key in screens:
            on_screen[screen_key] = True

    for screen_key in on_screen:
        screen = screens[screen_key]
        screen["actions"] = [
            {
                "action_id": _slug("use", screen_key),
                "description": f"The user works through the {screen_key} screen",
                # The screen's own citation, not the interactions'.
                "source_refs": list(screen["source_refs"]),
            }
        ]
    return _draft_around(screens)


# --- a deliberately different interaction pattern -----------------------------
#
# The 219-observation capture is one shape: many screens, many interactions,
# many navigations. A contract that only holds there is a contract tuned to one
# website. This is its opposite — a single-page app: one screen key, no
# navigation at all, and every interaction repeated on the same view.


def spa_capture_data(*, interactions: int = 60) -> dict[str, Any]:
    """One screen, `interactions` interactions on it, zero navigations.

    The SPA case: the view never changes, so nothing the recorder would call a
    movement ever happens, and every observation lands on one screen key.
    """
    url = "https://app.test/board"
    controls = [
        {"role": "button", "name": "Add card"},
        {"role": "textbox", "name": "Card title"},
        {"role": "button", "name": "Archive"},
    ]
    observations: list[dict[str, Any]] = [
        {
            "index": 0,
            "kind": "screen",
            "url": url,
            "screen_key": "board",
            "title": "Board",
            "headings": ["Board"],
            "controls": controls,
            "links": [],
            "text": "A single-page board that never navigates away.",
        }
    ]
    for index in range(interactions):
        observations.append(
            {
                "index": len(observations),
                "kind": "action",
                "url": url,
                "screen_key": "board",
                # Repeats the same few controls, which is what an SPA records.
                "target": controls[index % len(controls)],
                "action": "click" if index % 2 else "fill",
            }
        )
    return {
        "capture_version": 1,
        "start_url": url,
        "metadata": {"recorded_by": "fixture", "recorder": "playwright-chromium"},
        "observations": observations,
    }


def spa_segments(*, interactions: int = 60) -> list[SourceSegment]:
    """Segments of the single-page capture."""
    return segments_from(spa_capture_data(interactions=interactions))


# --- scripting a staged run, now that stage 1b exists -------------------------


def screen_action_responses(
    draft_data: dict[str, Any], segments: list[Any]
) -> list[dict[str, Any]]:
    """The stage-1b responses a staged run over `segments` will ask for.

    One per screen that has at least one recorded interaction, in the order
    `FlowReconstructionService._reconstruct_actions` walks them.

    **Mirrors the service rather than re-deriving its rules.** This used to
    collect the screen keys itself from `observation_kind == "screen"` and pair
    them with the draft positionally - the same two assumptions the service
    held, so the fixture agreed with the production code about a capture both
    had wrong. A screen the walkthrough *acted on without describing* appeared
    in neither, so the script was one response short of what the run would ask
    for and no test could reach the failure.

    So the keys come from `SourceEvidence` and the draft screen comes from
    `app.flow.screen_binding`, exactly as the service gets them. For a capture
    that describes every screen in order this produces what it always did.
    """
    evidence = _evidence_of(segments)
    screens = [_Bindable(screen) for screen in draft_data["screens"]]
    binding = bind_screens(screens, evidence.screens, screen_keys=list(evidence.screens))
    by_screen = evidence.interactions_by_screen()

    responses: list[dict[str, Any]] = []
    for screen_key in evidence.screens:
        if not by_screen.get(screen_key):
            continue
        index = binding.index_of(screen_key)
        if index is None:
            continue
        responses.append({"actions": draft_data["screens"][index].get("actions", [])})
    return responses


class _Bindable:
    """A draft screen dict seen the way `bind_screens` reads a screen.

    The binding takes anything carrying `screen_id` and `source_refs`, which is
    what lets one implementation serve the service, a stored flow and this
    fixture without three code paths.
    """

    def __init__(self, screen: dict[str, Any]) -> None:
        self.screen_id = screen.get("screen_id", "")
        self.source_refs = [
            type("_Ref", (), {"segment_id": ref["segment_id"]})()
            for ref in screen.get("source_refs", ())
        ]


def staged_script(
    draft_data: dict[str, Any],
    navigation_data: dict[str, Any] | None = None,
    *,
    segments: list[Any],
) -> list[Any]:
    """Every response one staged run consumes: stage 1, each stage 1b, stage 2.

    `FakeProvider` raises on an unscripted call, so building the sequence from
    the evidence keeps "exactly these calls happen" enforced rather than
    asserted — which is the property the fake exists for.
    """
    script: list[Any] = [draft_data, *screen_action_responses(draft_data, segments)]
    if navigation_data is not None:
        script.append(navigation_data)
    return script
