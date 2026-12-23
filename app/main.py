"""FastAPI application entry point.

`/health` is the liveness probe. Every domain route is mounted from one object,
`app.api.v1.api_router`, under `/api/v1` — flow reconstruction and review, test
generation and review, export, evidence, budget and execution — so a new
resource is added to that aggregator rather than here. The `/demo` router is
mounted only when `DEMO_API_ENABLED` is on.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.config import get_settings


def _configure_logging(level_name: str) -> None:
    """Idempotent basic logging setup."""
    level = logging.getLevelName(level_name.upper())
    if not isinstance(level, int):
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Close every walkthrough browser when the process stops.

    A walkthrough is the one feature that leaves an operating-system process of
    its own behind: a real, usually *headed* Chromium owned by this process.
    Without this, a reload or a Ctrl-C during a recording leaves that window on
    the desktop with nothing left that knows about it, and an operator has to
    find and kill it by hand - exactly the leak `app.execution.local` was fixed
    for on Windows.

    Phase 2's execution workers live in a separate process and are untouched.
    Nothing is started here: a session begins only when someone asks for one.
    """
    try:
        yield
    finally:
        from app.walkthrough.session import shutdown_sessions

        stopped = shutdown_sessions()
        if stopped:
            logging.getLogger(__name__).info(
                "closed %d walkthrough browser(s) on shutdown", stopped
            )


def create_app() -> FastAPI:
    """FastAPI application factory."""
    settings = get_settings()
    _configure_logging(settings.app_log_level)
    if settings.auth_required and not settings.auth_tokens:
        # Starting open by accident is the failure this refuses (R-01).
        raise RuntimeError(
            "AUTH_REQUIRED is on but AUTH_TOKENS is empty: configure at least one "
            "token digest, or set APP_ENV=development for a local, unauthenticated run"
        )

    # The schema lists every route and its parameters: with auth on it is not
    # served to anonymous callers. Read it from a development deployment.
    docs = (
        {}
        if not settings.auth_required
        else {
            "docs_url": None,
            "redoc_url": None,
            "openapi_url": None,
        }
    )
    # The host-wide bound on concurrent walkthroughs comes from configuration
    # rather than the manager's own default. One per project is enforced
    # separately and always.
    from app.walkthrough.session import session_manager

    session_manager.max_sessions = settings.walkthrough_max_sessions

    app = FastAPI(
        **docs,
        lifespan=_lifespan,
        title="AI Testing Agent",
        version=__version__,
        summary="Phase 1 backend: ingestion, flow reconstruction, test generation, export.",
        debug=settings.app_debug,
        openapi_tags=[
            {"name": "meta", "description": "Liveness and version information."},
            {
                "name": "flow",
                "description": (
                    "Flow reconstruction (M3): **source segments → LLM → Flow JSON → "
                    "traceability validation → immutable FlowVersion**. Every generated "
                    "claim cites the segments it came from."
                ),
            },
            {
                "name": "review",
                "description": (
                    "Human review of a reconstructed flow (M4): a reviewer submits an "
                    "**edited Flow**, which becomes a new immutable FlowVersion only if it "
                    "still honours the traceability contract. Decided by rules, not by a "
                    "model — no LLM is involved."
                ),
            },
            {
                "name": "tests",
                "description": (
                    "Test generation (M5): **approved flow + source segments → LLM → "
                    "TestSuite JSON → traceability and screen-reference validation → "
                    "immutable TestCaseVersion**. The flow used is the one a human "
                    "approved, not necessarily the current one, and every generated "
                    "case cites the segments it came from."
                ),
            },
            {
                "name": "test-review",
                "description": (
                    "Human review, approval and Excel export of a generated test "
                    "suite (M6): a reviewer submits an **edited TestSuite**, which "
                    "becomes a new immutable TestCaseVersion only if it still "
                    "honours traceability and the screens of the flow it is pinned "
                    "to; approves one exact version; and downloads the approved "
                    "suite as `.xlsx`. Decided by rules, not by a model — no LLM is "
                    "involved and no tokens are spent."
                ),
            },
            {
                "name": "walkthrough",
                "description": (
                    "Website walkthrough capture (M2): an operator drives a **real "
                    "browser** and what they are shown is recorded as source "
                    "evidence — screens, the acts performed on them and the "
                    "navigations those caused — then ingested as an ordinary "
                    "document alongside PDFs and transcripts. **Not Phase 2 "
                    "execution**: nothing here checks a test case or records a "
                    "verdict. No LLM is involved in capture; the recorded "
                    "evidence is what flow reconstruction later reads."
                ),
            },
            {
                "name": "demo",
                "description": (
                    "Walkthrough of the implemented pipeline: "
                    "**website (application) → project (testing scope) → document → "
                    "adapter → normalization → segmentation → PostgreSQL**. "
                    "These endpoints call the ingestion service directly; no LLM is involved."
                ),
            },
        ],
    )

    # Production API. Routers are thin; business logic lives in the services.
    from fastapi import Depends, HTTPException, Request, status

    from app.api.v1 import api_router
    from app.core.auth import optional_actor, require_auth

    # Every v1 route requires a token when auth is on (R-01). Added here, at
    # the one mount point, so a new router cannot be mounted without it.
    app.include_router(api_router, dependencies=[Depends(require_auth)])

    @app.get("/api/v1/me", tags=["meta"])
    def me(request: Request) -> dict[str, object]:
        """Who the presented token identifies, and whether a token is needed.

        Open by design: the sign-in screen calls it before it has a token. A
        token that *is* presented and identifies no one is a 401 - auth on or
        off - so a client holding a stale or mistyped token learns it and
        drops it, instead of believing it is signed in.
        """
        actor = optional_actor(request)
        if actor is None and request.headers.get("authorization"):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                detail={"code": "unauthenticated", "message": "this token is not recognised"},
                headers={"WWW-Authenticate": "Bearer"},
            )
        return {"actor": actor, "auth_required": settings.auth_required}

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, str]:
        """Liveness probe.

        Intentionally does not touch the database — its purpose is to confirm
        the process is running. A separate readiness endpoint that checks
        the DB will be added in a later step.

        **`llm_provider` is here as a pre-flight check**, not as diagnostics.
        Generation costs real money, and the only way to know whether this
        process will call a model or the development stand-in
        (`app.llm.offline`) was previously to make the call and read the model
        name off the result — which is too late to find out. It is the
        configured *name* only: no key, no model, no endpoint, nothing secret,
        and nothing a caller could not already learn by generating once.
        """
        return {
            "status": "ok",
            "app": "ai-testing-agent",
            "version": __version__,
            "env": settings.app_env,
            "llm_provider": settings.llm_provider,
        }

    if settings.execution_mode == "local":
        # The vendored runner reports its screenshots as `/evidence/<case>/<file>`
        # - the path the execution service serves them from. In local mode no
        # execution service exists, so without this every link a run records
        # would be dead. Read-only, behind the same auth as the API, and
        # confined to the evidence folder: a path that resolves outside it
        # (`..`, a symlink) is a 404, never a file.
        from pathlib import Path

        from fastapi.responses import FileResponse

        evidence_root = Path(settings.execution_evidence_dir).resolve()

        @app.get(
            "/evidence/{path:path}",
            tags=["execution"],
            dependencies=[Depends(require_auth)],
        )
        def local_evidence(path: str) -> FileResponse:
            target = (evidence_root / path).resolve()
            if not target.is_relative_to(evidence_root) or not target.is_file():
                raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no such evidence file")
            return FileResponse(target, headers={"X-Content-Type-Options": "nosniff"})

    if settings.demo_api_enabled:
        # Demo walkthrough for M1 + M2. Adds no business logic: the endpoints
        # call the existing ingestion service and ORM models.
        from app.demo import router as demo_router

        app.include_router(demo_router, dependencies=[Depends(require_auth)])

    return app


# Uvicorn entry point: `uvicorn app.main:app --reload`
app = create_app()
