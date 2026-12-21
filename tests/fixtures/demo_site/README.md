# Walkthrough recorder fixture

A tiny, self-contained site for exercising `python -m app.walkthrough.record`
against something real. Three static pages, no backend, no network, no
dependencies.

**This is a test fixture, not part of the product.** It is not the production
wireframe and nothing in `app/` imports it.

## Serve it

```bash
python -m http.server 8001 --directory tests/fixtures/demo_site
```

Then open <http://localhost:8001/>. Port 8001 keeps it clear of `uvicorn` on
8000.

## The flow

| Page | URL | `screen_key` | What is there |
|---|---|---|---|
| Sign in | `/` | `home` | Email (`type=email`, required), Password (`type=password`, required), **Log in** button, **Forgot password** link |
| Dashboard | `/dashboard.html` | `dashboard.html` | `<h1>Dashboard</h1>`, account details, projects table, **Log out** button |
| Reset password | `/forgot.html` | `forgot.html` | Email field, **Send reset link** button, back link |

Sign in with any non-empty email containing `@` and any non-empty password.
Leaving either blank, or omitting the `@`, shows an inline error and stays on
the page — useful for recording the failure branch too.

## Why separate pages

The recorder notices a navigation by comparing `page.url` between observations.
A single-page app that swapped state in JavaScript would change no URL and
therefore produce **no navigation observations at all**. Every transition here
is a real document navigation:

* Log in → `dashboard.html` (JS `location.href`, so nothing lands in the URL)
* Log out → `./`
* Forgot password → `forgot.html`

Log out and the "Back to sign in" links target `./`, not `index.html`, so the
login screen keeps a single `screen_key`. Linking to `index.html` explicitly
would give the same page a second identity (`index.html` vs `home`).

## Determinism

No dates, counters, randomness or stored state. Two recordings of the same
walkthrough produce identical captures, which is what makes the fixture usable
as a regression check.

## Accessibility

Every control has a real `<label for>` or button text, so the recorder resolves
an accessible name for each one — `Email`, `Password`, `Log in`, `Log out`,
`Forgot password`. The error message carries `role="alert"` and the reset
confirmation `role="status"`.

## Recording against it

Requires the optional browser dependency:

```bash
pip install -e ".[walkthrough]"
python -m playwright install chromium

python -m app.walkthrough.record \
    --url http://localhost:8001/ \
    --out login.walkthrough.json
```

Walk through it, press Enter, then upload `login.walkthrough.json` to
`POST /demo/ingest/file` to turn it into `SourceSegment`s.

**A password typed into this fixture is never captured.** The capture contracts
have no field for a typed value, and the observer script reports only each
control's role and accessible name.
