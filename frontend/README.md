# AI Testing Agent — frontend

The review UI for the AI testing agent: a Next.js (App Router) app in React
and TypeScript. It talks to the FastAPI backend through same-origin paths
(`/api/v1/*` and `/demo/*`), which Next proxies to the backend.

## Scripts

```bash
npm run dev        # Next dev server
npm run build      # production build
npm start          # serve the production build
npm run check      # typecheck + oxlint + unit tests (node --test)
```

Unit tests live in `tests/` and run on Node's built-in test runner; they
cover the pure modules under `src/lib` and the API client and services
against a recorded `fetch`.

## Sign-in

When the backend requires authentication, `GET /api/v1/me` reports
`auth_required: true` and the app sends you to `/sign-in`, where you paste
your API token. The token is kept in `sessionStorage` (key `qa_api_token`)
for the current tab only — never in `localStorage` or a URL — and is sent
as `Authorization: Bearer <token>` on every API request. A 401 clears it and
returns you to sign-in. When the backend does not require auth, the app
works without a token.

## Backend address

The dev server and `next start` proxy `/api/*` and `/demo/*` to the FastAPI
backend. Set `BACKEND_URL` to point at it (default `http://127.0.0.1:8001`):

```bash
BACKEND_URL=https://qa-api.internal.example npm run build
```
