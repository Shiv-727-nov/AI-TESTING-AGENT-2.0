"""Production HTTP routers.

Versioned under `/api/v1` (see `app.api.v1`). Routers here are thin: they
validate input, resolve the session dependency, call a service, and shape the
response. Business logic lives in the service packages (`app.flow`,
`app.ingestion`), never in a router.

The `/demo` router is separate and unrelated — it is a walkthrough of M1 + M2
and is not part of the production API.
"""
