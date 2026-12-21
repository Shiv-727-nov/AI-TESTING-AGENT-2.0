"""Read-time screen identity: host and hash route (P1-D).

`screen_key_for` builds a screen's key from the URL *path* alone, so three
genuinely different screens shared one key:

    app.example.com/login  ==  id.example.net/login   (sign-in on another origin)
    /dashboard#/settings/profile  ==  /dashboard#/settings/billing  (an SPA)

`SourceEvidence` keys interactions, controls and navigations by screen key, so a
collision fuses evidence from different screens: a control observed on the
identity provider's page becomes a control the flow must represent on the
application's own login screen, and no correct flow can satisfy that.

Folding happens on **read**, exactly as `canonical_screen_key` already folds the
default document: evidence is rebuilt from segment metadata on every run, so a
capture already in the database is corrected too, and the stored `screen_key`
stays byte-for-byte what the recorder wrote. Nothing here changes what is
captured or persisted.

**Query strings stay folded.** `?tab=orders` and `?tab=returns` are one screen;
that is a deliberate, documented decision and this module must not disturb it.

**A bare fragment is not a route.** `#top` addresses a position on the screen
you are already on, so it is the same screen. Only a fragment that looks like a
path (`#/orders`, `#!/orders`) is a route.

**The common case must not move.** Almost every capture visits one host, and
qualifying those keys would rename every screen in every existing project for no
gain. So the host is added only when it differs from the walkthrough's own
starting host.
"""

import json
import uuid
from typing import Any

import pytest

from app.core.ids import make_segment_id
from app.flow.completeness import (
    SourceEvidence,
    canonical_screen_identity,
    canonical_screen_key,
    check_control_coverage,
    primary_host_of,
)
from app.ingestion.base import RawInput
from app.ingestion.registry import default_registry
from app.ingestion.segmentation import segment_document
from app.ingestion.walkthrough import screen_key_for
from app.schemas.source import SourceSegment

APP = "https://app.example.com"
IDP = "https://id.example.net"


# --- building captures ---------------------------------------------------------


def _capture(observations: list[dict[str, Any]], *, start_url: str = APP + "/") -> dict[str, Any]:
    return {
        "capture_version": 1,
        "start_url": start_url,
        "observations": observations,
        "metadata": {"recorder": "test"},
    }


def _screen(
    index: int, url: str, *, controls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "kind": "screen",
        "index": index,
        "url": url,
        "screen_key": screen_key_for(url),
        "title": "A screen",
        "headings": [],
        "controls": controls or [],
        "links": [],
        "text": "Some visible text on the screen.",
    }


def _action(index: int, url: str, name: str, *, role: str = "button") -> dict[str, Any]:
    return {
        "kind": "action",
        "index": index,
        "url": url,
        "screen_key": screen_key_for(url),
        "action": "click",
        "target": {"role": role, "name": name, "selector": None},
    }


def _navigation(index: int, from_url: str, to_url: str, trigger: int | None) -> dict[str, Any]:
    return {
        "kind": "navigation",
        "index": index,
        "from_url": from_url,
        "to_url": to_url,
        "from_screen_key": screen_key_for(from_url),
        "to_screen_key": screen_key_for(to_url),
        "trigger_index": trigger,
    }


def segments_of(capture: dict[str, Any]) -> list[SourceSegment]:
    """Through the real adapter and segmenter, so the metadata is real."""
    raw = RawInput(
        name="identity.walkthrough.json",
        content=json.dumps(capture).encode("utf-8"),
    )
    document = default_registry().select(raw).normalize(raw)
    document_id = uuid.uuid4()
    return [
        SourceSegment(
            segment_id=make_segment_id(document_id, draft.ordinal),
            text=draft.text,
            source_type=draft.source_type,
            ordinal=draft.ordinal,
            metadata=draft.metadata,
        )
        for draft in segment_document(document)
    ]


# --- the common case does not move ---------------------------------------------


def test_a_single_host_capture_keeps_every_key_unqualified() -> None:
    """The zero-churn guard: one host means the keys read as they always have."""
    evidence = SourceEvidence.from_segments(
        segments_of(
            _capture(
                [
                    _screen(0, APP + "/"),
                    _action(1, APP + "/", "Log in"),
                    _navigation(2, APP + "/", APP + "/dashboard", 1),
                    _screen(3, APP + "/dashboard"),
                ]
            )
        )
    )

    assert sorted(evidence.screens) == ["dashboard", "home"]


def test_the_default_document_is_still_folded() -> None:
    evidence = SourceEvidence.from_segments(
        segments_of(_capture([_screen(0, APP + "/"), _screen(1, APP + "/index.html")]))
    )

    assert sorted(evidence.screens) == ["home"], "one screen under two URL variants"


def test_a_query_string_is_still_one_screen() -> None:
    """The intentional fold, restated so this change cannot quietly undo it."""
    evidence = SourceEvidence.from_segments(
        segments_of(
            _capture(
                [
                    _screen(0, APP + "/dashboard?tab=orders"),
                    _screen(1, APP + "/dashboard?tab=returns"),
                ]
            )
        )
    )

    assert sorted(evidence.screens) == ["dashboard"]


# --- a different host is a different screen ------------------------------------


def test_an_sso_excursion_is_not_the_application_login_screen() -> None:
    evidence = SourceEvidence.from_segments(
        segments_of(
            _capture(
                [
                    _screen(0, APP + "/login"),
                    _navigation(1, APP + "/login", IDP + "/login", None),
                    _screen(2, IDP + "/login"),
                ]
            )
        )
    )

    assert sorted(evidence.screens) == ["id.example.net/login", "login"]


def test_a_control_on_the_identity_provider_is_not_required_on_the_app_screen() -> None:
    """The failure in full: a flow representing only its own screen is valid."""
    capture = _capture(
        [
            _screen(
                0, APP + "/login", controls=[{"role": "button", "name": "Sign in with Google"}]
            ),
            _navigation(1, APP + "/login", IDP + "/login", None),
            _screen(2, IDP + "/login", controls=[{"role": "textbox", "name": "Email or phone"}]),
        ]
    )
    evidence = SourceEvidence.from_segments(segments_of(capture))

    identities = sorted((c.screen_key, c.name) for c in evidence.controls)
    assert identities == [
        ("id.example.net/login", "Email or phone"),
        ("login", "Sign in with Google"),
    ]


def test_returning_from_sso_resolves_the_navigation_origin() -> None:
    """A navigation carries no `from_url`, so the origin is resolved by key."""
    evidence = SourceEvidence.from_segments(
        segments_of(
            _capture(
                [
                    _screen(0, APP + "/login"),
                    _navigation(1, APP + "/login", IDP + "/login", None),
                    _screen(2, IDP + "/login"),
                    _action(3, IDP + "/login", "Next"),
                    _navigation(4, IDP + "/login", APP + "/dashboard", 3),
                    _screen(5, APP + "/dashboard"),
                ]
            )
        )
    )

    movements = sorted(evidence.movement_screens.values())
    assert movements == [
        ("id.example.net/login", "dashboard"),
        ("login", "id.example.net/login"),
    ]


# --- an SPA hash route is a screen ---------------------------------------------


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("#/settings/profile", "#/settings/billing", 2),
        ("#!/orders", "#!/returns", 2),
        ("#top", "#section-2", 1),
        ("#", "", 1),
    ],
    ids=["hash-routes", "hashbang-routes", "bare-anchors", "empty-fragment"],
)
def test_a_fragment_is_a_screen_only_when_it_is_a_route(
    first: str, second: str, expected: int
) -> None:
    evidence = SourceEvidence.from_segments(
        segments_of(
            _capture(
                [
                    _screen(0, APP + "/dashboard" + first),
                    _screen(1, APP + "/dashboard" + second),
                ]
            )
        )
    )

    assert len(evidence.screens) == expected


def test_a_hash_route_keeps_its_path_prefix() -> None:
    evidence = SourceEvidence.from_segments(
        segments_of(_capture([_screen(0, APP + "/app#/settings/profile")]))
    )

    assert sorted(evidence.screens) == ["app#/settings/profile"]


def test_a_record_id_in_a_hash_route_does_not_fork_the_screen() -> None:
    """The same masking the path already gets, for the same reason."""
    evidence = SourceEvidence.from_segments(
        segments_of(
            _capture(
                [
                    _screen(0, APP + "/app#/orders/1041/edit"),
                    _screen(1, APP + "/app#/orders/2298/edit"),
                ]
            )
        )
    )

    assert sorted(evidence.screens) == ["app#/orders/{id}/edit"]


# --- nothing stored changes ----------------------------------------------------


def test_the_stored_screen_key_is_the_recorder_s_own() -> None:
    """Read-time only: the segment still holds exactly what was captured."""
    capture = _capture([_screen(0, APP + "/login"), _screen(1, IDP + "/login")])
    stored = [s.metadata["screen_key"] for s in segments_of(capture)]

    assert stored == ["login", "login"], "both recorded under the colliding key"


def test_screen_key_for_is_unchanged() -> None:
    """The capture-time function is deliberately untouched by this change."""
    assert screen_key_for(APP + "/login") == "login"
    assert screen_key_for(IDP + "/login") == "login"
    assert screen_key_for(APP + "/app#/settings") == "app"


def test_a_capture_without_urls_still_builds_evidence() -> None:
    """Compatibility: metadata written before the URL was recorded.

    `observation_metadata` has always carried `url`, but evidence must not
    *require* it — a segment is read defensively everywhere else in this module.
    """
    document_id = uuid.uuid4()
    segments = [
        SourceSegment(
            segment_id=make_segment_id(document_id, ordinal),
            text=f"Screen {ordinal}.",
            source_type="html",  # type: ignore[arg-type]
            ordinal=ordinal,
            metadata={
                "observation_kind": kind,
                "observation_index": ordinal,
                "screen_key": key,
                "control_count": 0,
            },
        )
        for ordinal, (kind, key) in enumerate(
            [("screen", "login"), ("action", "login"), ("screen", "index.html")]
        )
    ]
    for segment in segments:
        assert "url" not in segment.metadata

    evidence = SourceEvidence.from_segments(segments)
    assert sorted(evidence.screens) == ["home", "login"]
    assert len(evidence.interactions) == 1


# --- the function itself -------------------------------------------------------


def test_canonical_screen_identity_without_a_url_is_the_key_only_fold() -> None:
    assert canonical_screen_identity("index.html") == canonical_screen_key("index.html")
    assert canonical_screen_identity("docs/index.html") == "docs"


def test_canonical_screen_identity_is_idempotent() -> None:
    """Applied twice must equal applied once, as the key-only fold is."""
    for key, url in [
        ("login", IDP + "/login"),
        ("dashboard", APP + "/dashboard#/settings/profile"),
        ("home", APP + "/"),
    ]:
        once = canonical_screen_identity(key, url=url, primary_host="app.example.com")
        assert canonical_screen_identity(once) == once, key


def test_the_primary_host_can_be_supplied_explicitly() -> None:
    """What bounded chunking needs: one host for every chunk of one capture.

    Derived per call, a chunk that happens to start on the identity provider
    would qualify the application's own screens instead, and two chunks of one
    walkthrough would disagree about what a screen is called.
    """
    key = canonical_screen_identity("login", url=IDP + "/login", primary_host="id.example.net")
    assert key == "login", "the primary host is never qualified"

    other = canonical_screen_identity("login", url=APP + "/login", primary_host="id.example.net")
    assert other == "app.example.com/login"


def test_the_primary_host_is_the_first_observation_that_carries_one() -> None:
    segments = segments_of(
        _capture(
            [
                _screen(0, APP + "/login"),
                _navigation(1, APP + "/login", IDP + "/login", None),
                _screen(2, IDP + "/login"),
            ]
        )
    )

    assert primary_host_of(segments) == "app.example.com"


def test_the_host_comparison_ignores_case_and_default_ports() -> None:
    for url in ("https://APP.example.com/login", "https://app.example.com:443/login"):
        assert (
            canonical_screen_identity("login", url=url, primary_host="app.example.com") == "login"
        ), url


def test_a_non_default_port_is_a_different_host() -> None:
    """A staging app on :8443 is not the production app."""
    key = canonical_screen_identity(
        "login", url="https://app.example.com:8443/login", primary_host="app.example.com"
    )
    assert key == "app.example.com:8443/login"


def test_evidence_building_is_deterministic() -> None:
    capture = _capture(
        [
            _screen(0, APP + "/login"),
            _navigation(1, APP + "/login", IDP + "/login", None),
            _screen(2, IDP + "/login", controls=[{"role": "textbox", "name": "Email"}]),
            _action(3, IDP + "/login", "Next"),
        ]
    )
    first = SourceEvidence.from_segments(segments_of(capture))
    second = SourceEvidence.from_segments(segments_of(capture))

    assert sorted(first.screens) == sorted(second.screens)
    assert sorted(first.movement_screens.values()) == sorted(second.movement_screens.values())
    assert sorted(c.screen_key for c in first.controls) == sorted(
        c.screen_key for c in second.controls
    )


def test_a_colliding_control_becomes_a_demand_that_can_be_satisfied() -> None:
    """The end-to-end point of P1-D.

    One control on the application and one on the identity provider. Both are
    genuinely observed, so completeness is right to require both — the defect
    was never that it asked, but that it asked the impossible: keyed on `login`,
    the two became two `ControlIdentity` values on one screen, and
    `check_control_coverage` demands an element *of its own* for each. A flow
    declaring the one screen the application has could not satisfy that, and a
    flow declaring `login` twice would describe an application that does not
    exist.

    Now each control is required on the screen it was observed on, so declaring
    both screens satisfies the guard. The demand is unchanged in strength and
    merely attributed correctly.
    """
    from app.schemas.enums import SourceConfidence
    from app.schemas.flow import Element, Screen
    from app.schemas.source import SourceRef

    capture = _capture(
        [
            _screen(
                0, APP + "/login", controls=[{"role": "button", "name": "Sign in with Google"}]
            ),
            _navigation(1, APP + "/login", IDP + "/login", None),
            _screen(2, IDP + "/login", controls=[{"role": "textbox", "name": "Email or phone"}]),
        ]
    )
    segments = segments_of(capture)
    evidence = SourceEvidence.from_segments(segments)
    app_segment, idp_segment = segments[0].segment_id, segments[2].segment_id

    def screen(screen_id: str, label: str, segment_id: str) -> Any:
        ref = SourceRef(segment_id=segment_id, confidence=SourceConfidence.EXPLICIT)
        return Screen(
            screen_id=screen_id,
            name=screen_id,
            elements=[
                Element(
                    element_id=f"{screen_id}-control",
                    label=label,
                    element_type="button" if "Google" in label else "input",
                    source_refs=[ref],
                )
            ],
            actions=[],
            source_refs=[ref],
        )

    # Each control on the screen it was observed on: satisfied.
    both = [
        screen("login", "Sign in with Google", app_segment),
        screen("idp-login", "Email or phone", idp_segment),
    ]
    problems = check_control_coverage(both, evidence, screen_keys=["login", "id.example.net/login"])
    assert problems == [], [p.detail for p in problems]

    # Declaring only the application's screen leaves the identity provider's
    # control unrepresented, and the problem names the IdP screen rather than
    # blaming the application's.
    only_app = [screen("login", "Sign in with Google", app_segment)]
    unrepresented = check_control_coverage(only_app, evidence, screen_keys=["login"])
    assert [p.screen_key for p in unrepresented] == ["id.example.net/login"]


# --- the mirrored masking must not drift ---------------------------------------


def test_the_hash_route_masking_mirrors_the_recorder() -> None:
    """Drift guard, in the convention this module already uses for its keys.

    `app.flow.completeness` must not import an ingestion package, so the
    record-identifier rule is mirrored rather than imported. A hash route is a
    path, so the two definitions have to agree: if `screen_key_for` learns to
    mask something new, this must learn it too.
    """
    for component in ("1041", "0", "9" * 12, "a" * 12, "deadbeefcafe", str(uuid.uuid4())):
        path_key = screen_key_for(f"https://h.test/orders/{component}/edit")
        route_key = canonical_screen_identity(
            "app", url=f"https://h.test/app#/orders/{component}/edit", primary_host="h.test"
        )
        assert path_key == "orders/{id}/edit", component
        assert route_key == "app#/orders/{id}/edit", component

    # And what must NOT be masked, by either of them.
    for component in ("edit", "2b", "abc", "orders"):
        assert "{id}" not in screen_key_for(f"https://h.test/x/{component}"), component
        assert "{id}" not in canonical_screen_identity(
            "app", url=f"https://h.test/app#/x/{component}", primary_host="h.test"
        ), component
