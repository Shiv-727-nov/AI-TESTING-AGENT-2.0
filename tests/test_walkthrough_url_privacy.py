"""A recorded URL must not carry a credential (privacy, capture contract).

`app.ingestion.walkthrough` states that the capture contracts cannot carry a
secret "by construction rather than by filtering", because no model has a field
for a typed value. The URL fields were the hole in that claim: a form submitted
with `method="get"` puts every field it collected into the query string, and the
browser then navigates to it. A live recording against a generic local form
fixture produced exactly this, with the passphrase in clear text:

    navigation  to_url = /next.html?full_name=Ada+Lovelace&secret=<passphrase>&...
    screen      url    = /next.html?full_name=Ada+Lovelace&secret=<passphrase>&...

That reached the capture file and, through `observation_metadata`, the `url` key
of every persisted segment's metadata — so a credential was written to the
database. The rendered claim was never affected (`render_screen` uses
`url_path_for`, which is path-only), which is why no existing test caught it.

This is not specific to passwords or to form submission. A query string is where
the web puts an OAuth `code`, a password-reset `token`, a session id, an
invitation key and a search term, and a URL fragment is where the OAuth implicit
flow puts an `access_token`.

**What is kept.** Scheme, host, port and path, which is what identity needs, and
a fragment that is a *route* (`#/settings`), which `canonical_screen_identity`
needs to tell one SPA screen from another. Nothing else was ever read: both
`screen_key_for` and `url_path_for` already discarded the query string, so
dropping it loses no information any consumer had.

Enforced in the contract models rather than in the recorder, so one rule covers
both a new recording and a capture file recorded before the rule existed.
"""

import json
import uuid

import pytest
from pydantic import ValidationError

from app.core.ids import make_segment_id
from app.flow.completeness import SourceEvidence, canonical_screen_identity
from app.ingestion.base import RawInput
from app.ingestion.registry import default_registry
from app.ingestion.segmentation import segment_document
from app.ingestion.walkthrough import (
    ActionObservation,
    ActionTarget,
    NavigationObservation,
    ScreenObservation,
    WalkthroughCapture,
    screen_key_for,
)
from app.schemas.source import SourceSegment

SECRET = "correct-horse-battery-staple"
HOST = "https://app.example.test"

#: The shape the live browser run produced, with the passphrase in the query.
LEAKING_URL = (
    f"{HOST}/next.html?full_name=Ada+Lovelace&email=a%40b.test&secret={SECRET}&terms=on&plan=pro"
)


def _screen(url: str) -> ScreenObservation:
    return ScreenObservation(index=0, url=url, screen_key=screen_key_for(url))


# --- the contract drops what it must not carry ---------------------------------


def test_a_screen_url_keeps_no_query_string() -> None:
    observation = _screen(LEAKING_URL)

    assert observation.url == f"{HOST}/next.html"
    assert SECRET not in observation.model_dump_json()


def test_an_action_url_keeps_no_query_string() -> None:
    observation = ActionObservation(
        index=0,
        url=LEAKING_URL,
        screen_key=screen_key_for(LEAKING_URL),
        action="click",
        target=ActionTarget(role="button", name="Continue"),
    )

    assert observation.url == f"{HOST}/next.html"
    assert SECRET not in observation.model_dump_json()


def test_both_navigation_urls_keep_no_query_string() -> None:
    observation = NavigationObservation(
        index=0,
        from_url=LEAKING_URL,
        to_url=f"{HOST}/done?token={SECRET}",
        from_screen_key="next.html",
        to_screen_key="done",
    )

    assert observation.from_url == f"{HOST}/next.html"
    assert observation.to_url == f"{HOST}/done"
    assert SECRET not in observation.model_dump_json()


@pytest.mark.parametrize(
    "url",
    [
        f"{HOST}/callback?code={SECRET}",
        f"{HOST}/reset?token={SECRET}",
        f"{HOST}/callback#access_token={SECRET}",
        f"{HOST}/callback#id_token={SECRET}&state=xyz",
        f"{HOST}/search?q={SECRET}",
        f"{HOST}/page;jsessionid={SECRET}",
    ],
    ids=["oauth-code", "reset-token", "implicit-token", "id-token", "search", "path-param"],
)
def test_no_credential_bearing_url_shape_survives(url: str) -> None:
    """Query strings, token fragments and path parameters alike."""
    assert SECRET not in _screen(url).url, url


def test_the_whole_capture_carries_no_secret() -> None:
    capture = WalkthroughCapture(
        start_url=LEAKING_URL,
        observations=[
            _screen(LEAKING_URL),
            NavigationObservation(
                index=1,
                from_url=LEAKING_URL,
                to_url=f"{HOST}/done?token={SECRET}",
                from_screen_key="next.html",
                to_screen_key="done",
            ),
        ],
    )

    assert SECRET not in capture.model_dump_json()
    assert SECRET not in json.dumps(capture.model_dump(mode="json"))


# --- what identity needs is kept -----------------------------------------------


def test_a_route_fragment_survives() -> None:
    """`canonical_screen_identity` needs it to tell two SPA screens apart."""
    observation = _screen(f"{HOST}/app#/settings/profile")

    assert observation.url == f"{HOST}/app#/settings/profile"


def test_a_hashbang_route_survives() -> None:
    assert _screen(f"{HOST}/app#!/orders").url == f"{HOST}/app#!/orders"


def test_an_in_page_anchor_is_dropped() -> None:
    """Not a route, and it is where an implicit-flow token would sit."""
    assert _screen(f"{HOST}/docs#section-2").url == f"{HOST}/docs"


def test_the_host_port_and_path_are_preserved_exactly() -> None:
    """All three are load-bearing for read-time screen identity."""
    url = "http://staging.example.test:8443/a/b/c"
    assert _screen(url).url == url


def test_a_route_fragment_still_separates_spa_screens_after_sanitising() -> None:
    """End to end with P1-D: the two survive sanitising as distinct screens."""
    profile = _screen(f"{HOST}/app?session={SECRET}#/settings/profile")
    billing = _screen(f"{HOST}/app?session={SECRET}#/settings/billing")

    first = canonical_screen_identity(
        profile.screen_key, url=profile.url, primary_host="app.example.test"
    )
    second = canonical_screen_identity(
        billing.screen_key, url=billing.url, primary_host="app.example.test"
    )
    assert first != second
    assert first == "app#/settings/profile"
    assert SECRET not in first + second


def test_sanitising_is_idempotent_and_deterministic() -> None:
    once = _screen(LEAKING_URL).url
    assert _screen(once).url == once
    assert _screen(LEAKING_URL).url == once


def test_the_screen_key_is_unchanged_by_this() -> None:
    """It already dropped the query, so nothing about identity moves."""
    assert screen_key_for(LEAKING_URL) == "next.html"
    assert _screen(LEAKING_URL).screen_key == "next.html"


def test_a_url_that_is_only_a_query_still_validates() -> None:
    """Sanitising must not empty a `NonEmptyStr` field."""
    assert _screen(f"{HOST}?a=1").url == f"{HOST}/"


def test_a_non_url_string_is_left_alone_rather_than_emptied() -> None:
    """Defensive: a recorder reporting something unparseable must not crash."""
    assert _screen("about:blank").url == "about:blank"


def test_a_blank_url_is_still_refused() -> None:
    with pytest.raises(ValidationError):
        ScreenObservation(index=0, url="   ", screen_key="home")


# --- an already-recorded capture file is sanitised on the way in ---------------


def test_ingesting_an_older_leaking_capture_persists_no_secret() -> None:
    """The reason this lives in the contract: files already on disk.

    A capture recorded before this rule still parses, and the credential its
    URLs carry never reaches a segment's metadata — which is what was being
    written to the database.
    """
    capture = {
        "capture_version": 1,
        "start_url": LEAKING_URL,
        "observations": [
            {
                "kind": "screen",
                "index": 0,
                "url": LEAKING_URL,
                "screen_key": "next.html",
                "title": "Second Step",
                "headings": [],
                "controls": [],
                "links": [{"name": "Back", "href": f"/index.html?secret={SECRET}"}],
                "text": "The walkthrough moved to another screen.",
            },
            {
                "kind": "navigation",
                "index": 1,
                "from_url": LEAKING_URL,
                "to_url": f"{HOST}/done?token={SECRET}",
                "from_screen_key": "next.html",
                "to_screen_key": "done",
                "trigger_index": None,
            },
        ],
        "metadata": {},
    }
    raw = RawInput(name="older.walkthrough.json", content=json.dumps(capture).encode("utf-8"))
    document = default_registry().select(raw).normalize(raw)
    drafts = segment_document(document)
    document_id = uuid.uuid4()
    segments = [
        SourceSegment(
            segment_id=make_segment_id(document_id, draft.ordinal),
            text=draft.text,
            source_type=draft.source_type,
            ordinal=draft.ordinal,
            metadata=draft.metadata,
        )
        for draft in drafts
    ]

    for segment in segments:
        assert SECRET not in json.dumps(segment.metadata), segment.segment_id
        assert SECRET not in segment.text, segment.segment_id

    # And the evidence built from them is still correct.
    #
    # **Both screens, and neither carrying the token.** `done` is a screen
    # because the capture recorded a movement into it, which is what gives the
    # edge an endpoint to name - see `SourceEvidence.screens`. The point this
    # test exists to make is unaffected and is now asserted directly: the key
    # is the URL's *path* component, so a query-string credential never becomes
    # a screen identity, and the screen's evidence is the sanitised navigation
    # segment rather than the raw URL.
    evidence = SourceEvidence.from_segments(segments)
    assert sorted(evidence.screens) == ["done", "next.html"]
    assert evidence.movement_screens == {segments[1].segment_id: ("next.html", "done")}
    leaked = json.dumps(
        {
            "screens": {key: sorted(ids) for key, ids in evidence.screens.items()},
            "movements": dict(evidence.movement_screens),
            "requirements": evidence.screen_requirements(),
            "recorded_keys": {key: list(keys) for key, keys in evidence.recorded_keys.items()},
        }
    )
    assert SECRET not in leaked, "no projection of the evidence carries the token"


def test_a_link_href_carries_no_credential_either() -> None:
    """A link is a URL the page offered, and hrefs carry tokens too."""
    observation = ScreenObservation(
        index=0,
        url=f"{HOST}/page",
        screen_key="page",
        links=[{"name": "Reset", "href": f"/reset?token={SECRET}"}],  # type: ignore[list-item]
    )

    assert SECRET not in observation.model_dump_json()
