"""A small local application with a sign-in, for end-to-end execution tests.

The brief asks for "a controlled local demonstration website for repeatable
integration testing", and this is it. It exists because the two things most
worth proving end to end cannot be proved against YouTube:

* **authenticated execution.** Automating a real Google sign-in in a test suite
  would be slow, flaky, and exactly the kind of thing `app.execution.auth`
  refuses to do. Here the sign-in is ours, so a test can prove the whole
  mechanism — credentials, storage state, reuse, expiry, and the refusal to run
  a protected case signed out — without touching anyone's account.
* **locator strategies.** Each control is addressable by a different ground, on
  purpose, so a test can show that the preference order in
  `app.testgen.phase2.evidence.Locator.render` picks what it claims to.

The markup is deliberately plain and the behaviour deliberately boring: this is
a fixture, not a demonstration of web development. What matters is that every
page is really served over HTTP and really rendered by a browser, so the DOM a
capture records is a DOM a browser produced.

**The session is a cookie and nothing more.** `demo_session=<token>` is set on a
successful sign-in and checked on `/dashboard` and `/orders`. There is no user
database, no hashing and no security property being modelled — a test needs a
page that is unreachable signed out, and that is all this provides.

Loopback only. No external network.
"""

from __future__ import annotations

import html
import secrets
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlsplit

#: The only account this app knows. Not a credential: it is written down here,
#: in the open, because it protects nothing.
DEMO_EMAIL = "demo.user@example.test"
DEMO_PASSWORD = "demo-password-not-a-secret"

#: The cookie whose presence means "signed in".
SESSION_COOKIE = "demo_session"

#: Issued once per process, so a stale cookie from an earlier run is rejected
#: and the expiry path can be exercised.
SESSION_TOKEN = secrets.token_hex(8)

_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title></head><body>
"""
_FOOT = "</body></html>\n"


def _page(title: str, body: str) -> str:
    return _HEAD.format(title=html.escape(title)) + body + _FOOT


#: Public landing page. The nav link carries an id; the search box carries a
#: placeholder and a test id but *no* usable accessible name, which is the case
#: that had no locator at all before the capture recorded more than a name.
HOME = _page(
    "Demo Shop",
    """
  <h1>Demo Shop</h1>
  <p>Everything you need, at prices we made up.</p>
  <nav>
    <a href="/catalogue" id="catalogue-nav">Catalogue</a>
    <a href="/login" data-testid="signin-link">Sign in</a>
  </nav>
  <form action="/catalogue" method="get">
    <input type="search" name="q" placeholder="Search products" data-testid="search-input">
    <button type="submit">Search</button>
  </form>
""",
)

CATALOGUE = _page(
    "Catalogue",
    """
  <h1>Catalogue</h1>
  <h2>In stock</h2>
  <ul>
    <li>Blue widget</li>
    <li>Red widget</li>
  </ul>
  <a href="/">Back to home</a>
""",
)

#: The sign-in form. Labels are properly associated, so `get_by_label` works
#: and so the accessible name computation has something to find.
LOGIN = _page(
    "Sign in",
    """
  <h1>Sign in</h1>
  <form action="/login" method="post">
    <label for="email">Email</label>
    <input id="email" name="email" type="email" required>
    <label for="password">Password</label>
    <input id="password" name="password" type="password" required>
    <button type="submit" data-testid="submit-login">Sign in</button>
  </form>
  <a href="/">Back to home</a>
""",
)

LOGIN_FAILED = _page(
    "Sign in",
    """
  <h1>Sign in</h1>
  <p id="login-error">Those details were not recognised.</p>
  <form action="/login" method="post">
    <label for="email">Email</label>
    <input id="email" name="email" type="email" required>
    <label for="password">Password</label>
    <input id="password" name="password" type="password" required>
    <button type="submit" data-testid="submit-login">Sign in</button>
  </form>
""",
)

#: Only reachable with the session cookie.
DASHBOARD = _page(
    "Dashboard",
    """
  <h1>Dashboard</h1>
  <p data-testid="welcome">Signed in as demo.user</p>
  <h2>Your orders</h2>
  <a href="/orders" data-testid="orders-link">View orders</a>
  <form action="/logout" method="post"><button type="submit">Sign out</button></form>
""",
)

ORDERS = _page(
    "Orders",
    """
  <h1>Orders</h1>
  <table>
    <tr><th>Order</th><th>Status</th></tr>
    <tr><td>A-1001</td><td>Delivered</td></tr>
  </table>
  <a href="/dashboard">Back to dashboard</a>
""",
)

#: Served instead of a protected page when there is no session. A test asserts
#: on this so "ran signed out" is distinguishable from "ran and failed".
SIGNED_OUT = _page(
    "Sign in required",
    """
  <h1>Sign in required</h1>
  <p id="signed-out">You must sign in to view this page.</p>
  <a href="/login">Sign in</a>
""",
)

PUBLIC_PAGES = {"/": HOME, "/catalogue": CATALOGUE, "/login": LOGIN}
PROTECTED_PAGES = {"/dashboard": DASHBOARD, "/orders": ORDERS}


class DemoAppHandler(BaseHTTPRequestHandler):
    """Serves the demo app. Silent, so the suite's output stays readable."""

    protocol_version = "HTTP/1.1"

    # --- plumbing ---------------------------------------------------------------

    def _send(
        self,
        status: int,
        body: str,
        *,
        headers: list[tuple[str, str]] | None = None,
    ) -> None:
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        for name, value in headers or []:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def _signed_in(self) -> bool:
        cookies = self.headers.get("Cookie") or ""
        return f"{SESSION_COOKIE}={SESSION_TOKEN}" in cookies

    def log_message(self, *_args: object) -> None:
        return

    # --- routes -----------------------------------------------------------------

    def do_GET(self) -> None:  # BaseHTTPRequestHandler's spelling, not ours
        path = urlsplit(self.path).path
        if path in PROTECTED_PAGES:
            if not self._signed_in():
                # 200 with a signed-out page rather than a redirect: the test
                # asserts on *what the browser is looking at*, and a redirect
                # would make that the login form, which is harder to tell from
                # a deliberate visit to it.
                self._send(200, SIGNED_OUT)
                return
            self._send(200, PROTECTED_PAGES[path])
            return
        page = PUBLIC_PAGES.get(path)
        if page is None:
            self._send(404, _page("Not found", "<h1>Not found</h1>"))
            return
        self._send(200, page)

    def do_POST(self) -> None:  # BaseHTTPRequestHandler's spelling, not ours
        path = urlsplit(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        form = parse_qs(self.rfile.read(length).decode("utf-8")) if length else {}

        if path == "/logout":
            self._send(
                200,
                SIGNED_OUT,
                headers=[("Set-Cookie", f"{SESSION_COOKIE}=; Path=/; Max-Age=0")],
            )
            return

        if path != "/login":
            self._send(404, _page("Not found", "<h1>Not found</h1>"))
            return

        email = (form.get("email") or [""])[0]
        password = (form.get("password") or [""])[0]
        if email == DEMO_EMAIL and password == DEMO_PASSWORD:
            self._send(
                200,
                DASHBOARD,
                headers=[("Set-Cookie", f"{SESSION_COOKIE}={SESSION_TOKEN}; Path=/; HttpOnly")],
            )
            return
        self._send(401, LOGIN_FAILED)
