"""A real, local demonstration website for the walkthrough tests to walk through.

The walkthrough brief is explicit that mocked browser tests are not enough, and
a fake page object would be the wrong thing to prove anyway: what the recorder
actually depends on is a *browser* reporting a real DOM - accessible names
computed by Chromium, form submissions the browser decides to make, history
entries it decides to push. None of that exists unless something is really
served over HTTP and really rendered.

So this serves four pages on loopback, with the shapes the capture contracts
have fields for:

* `/`                 - a landing page, so the opening navigation has somewhere
                        to go that is not already the interesting screen;
* `/login`            - a form with a **password field submitted by GET**;
* `/dashboard`        - headings, links and a checkbox, reached by submitting it;
* `/settings/profile` - a second screen, so navigation has two edges to record.

**The GET login form is the point, not an oversight.** `method="get"` puts
every field it collected into the query string, which is how a live recording
once captured a passphrase in clear text in a screen's `url` and a navigation's
`to_url`. Serving it that way is what lets a test assert, against a real
browser, that `app.ingestion.walkthrough.safe_url` keeps it out of the
evidence - rather than asserting it against a URL a test made up.

Loopback only, no external network, and nothing here is part of the
application: it is a fixture, in the same spirit as the target app
`backend-execution/tests/test_runners.py` serves for the Phase 2 runner.

The `demo_site` fixture itself lives in `tests/conftest.py`, so a test module
asks for it by parameter name rather than importing it - importing a fixture
makes every test that names it a redefinition of the imported symbol.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit

#: The passphrase a test types into the password field. If this string ever
#: appears in a capture, in a segment or in a log, the privacy claim is false.
SECRET_PASSPHRASE = "correct-horse-battery-staple-7719"

_LANDING = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Acme Portal</title></head>
<body>
  <h1>Acme Portal</h1>
  <p>Welcome to the Acme customer portal.</p>
  <a href="/login">Sign in</a>
</body></html>
"""

# `method="get"` deliberately: see this module's docstring.
_LOGIN = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Sign in</title></head>
<body>
  <h1>Sign in</h1>
  <form action="/dashboard" method="get">
    <label for="email">Email</label>
    <input id="email" name="email" type="email" required>
    <label for="passphrase">Passphrase</label>
    <input id="passphrase" name="passphrase" type="password" required>
    <button type="submit">Sign in</button>
  </form>
  <a href="/">Back</a>
</body></html>
"""

_DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Dashboard</title></head>
<body>
  <h1>Dashboard</h1>
  <h2>Recent orders</h2>
  <label for="notify">Email me about orders</label>
  <input id="notify" name="notify" type="checkbox">
  <a href="/settings/profile">Profile settings</a>
</body></html>
"""

_PROFILE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Profile settings</title></head>
<body>
  <h1>Profile settings</h1>
  <label for="display-name">Display name</label>
  <input id="display-name" name="display_name" type="text">
  <button type="button" id="save-profile">Save profile</button>
  <a href="/dashboard">Back to dashboard</a>
</body></html>
"""

_PAGES = {
    "/": _LANDING,
    "/login": _LOGIN,
    "/dashboard": _DASHBOARD,
    "/settings/profile": _PROFILE,
}


class SiteHandler(BaseHTTPRequestHandler):
    """Serves the four pages. Silent, so the suite's output stays readable."""

    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # BaseHTTPRequestHandler's spelling, not ours
        path = urlsplit(self.path).path
        body = _PAGES.get(path)
        if body is None:
            self.send_response(404)
            payload = b"not found"
            self.send_header("Content-Type", "text/plain; charset=utf-8")
        else:
            self.send_response(200)
            payload = body.encode("utf-8")
            self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        # No caching, so a second visit to a screen is really fetched again and
        # the browser reports the navigation the recorder is being tested on.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args: object) -> None:
        return
