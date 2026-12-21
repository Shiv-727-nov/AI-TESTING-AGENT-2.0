"""A saved walkthrough capture, as the browser recorder would write it.

Pure data — no Playwright, no browser. This is the seam the recorder will
produce and the adapter consumes, so every test downstream of capture runs
from here and needs nothing installed.

The capture covers one round trip: a login screen with two fields and a
button, the click on that button, and the navigation it causes. That is the
minimum that proves screens, form controls, actions, targets, transitions and
ordering all survive into `SourceSegment`s.
"""

import json
from typing import Any

from app.ingestion.walkthrough import WalkthroughCapture

LOGIN_URL = "https://shop.test/login"
DASHBOARD_URL = "https://shop.test/dashboard"


def capture_data() -> dict[str, Any]:
    """The capture as JSON-compatible data, so tests can mutate a copy."""
    return {
        "capture_version": 1,
        "start_url": LOGIN_URL,
        "metadata": {"recorded_by": "fixture"},
        "observations": [
            {
                "index": 0,
                "kind": "screen",
                "url": LOGIN_URL,
                "screen_key": "login",
                "title": "Sign in",
                "headings": ["Sign in"],
                "controls": [
                    {
                        "role": "textbox",
                        "name": "Email",
                        "input_type": "email",
                        "required": True,
                    },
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
                "screen_key": "login",
                "action": "fill",
                "target": {"role": "textbox", "name": "Email"},
            },
            {
                "index": 2,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": "login",
                "action": "fill",
                "target": {"role": "textbox", "name": "Password"},
            },
            {
                "index": 3,
                "kind": "action",
                "url": LOGIN_URL,
                "screen_key": "login",
                "action": "click",
                "target": {
                    "role": "button",
                    "name": "Log in",
                    "selector": "button[type=submit]",
                },
            },
            {
                "index": 4,
                "kind": "navigation",
                "from_url": LOGIN_URL,
                "to_url": DASHBOARD_URL,
                "from_screen_key": "login",
                "to_screen_key": "dashboard",
                "trigger_index": 3,
            },
            {
                "index": 5,
                "kind": "screen",
                "url": DASHBOARD_URL,
                "screen_key": "dashboard",
                "title": "Dashboard",
                "headings": ["Your account"],
                "controls": [{"role": "button", "name": "Log out"}],
                "links": [],
                "text": "Your account information is shown below.",
            },
        ],
    }


def capture() -> WalkthroughCapture:
    return WalkthroughCapture.model_validate(capture_data())


def capture_bytes(data: dict[str, Any] | None = None) -> bytes:
    """The capture as an uploadable file body."""
    return json.dumps(data if data is not None else capture_data()).encode("utf-8")
