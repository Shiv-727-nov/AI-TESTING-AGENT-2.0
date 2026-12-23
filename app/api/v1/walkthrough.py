"""Walkthrough endpoints: record a live website visit as source evidence (M2).

**This is Phase 1 ingestion, not Phase 2 execution.** The resemblance is
superficial and the distinction matters: Phase 2 drives a browser to *check* an
approved test case against an application and records a verdict; a walkthrough
drives a browser so a human can *show* the application, and records what was
observed as source evidence. Nothing here asserts, passes or fails anything, no
test case is involved, and no execution run is written. The two share
Playwright and nothing else - see `app.walkthrough.session` for why they cannot
even share a thread.

A thin HTTP layer over `app.walkthrough.session.WalkthroughSessionManager`,
following `app.api.v1.execution` exactly: the router parses the request, calls
the manager, maps domain errors onto status codes, and commits once. It owns no
browser, builds no capture and decides nothing about what an observation means.

**The pipeline a walkthrough joins.** A finished session is persisted by the
*existing* ingestion path - `IngestionService.ingest` with the capture named
`*.walkthrough.json` so the existing `WalkthroughAdapter` claims it - and
becomes an ordinary `Document` with ordinary `SourceSegment`s. There is
deliberately no second ingestion route and no walkthrough-shaped table: once
saved, a walkthrough is a source like a PDF is a source, so flow
reconstruction, traceability, review and test generation all reach it through
the machinery they already use, and a project may hold both.

**Ten endpoints**, and only four have an effect:

* `POST   .../walkthrough/sessions`                  - validate, then launch a browser.
* `GET    .../walkthrough/sessions`                  - this project's sessions, newest first.
* `GET    .../walkthrough/sessions/{id}`             - live status, for polling.
* `POST   .../walkthrough/sessions/{id}/pause`       - stop observing.
* `POST   .../walkthrough/sessions/{id}/resume`      - observe again.
* `POST   .../walkthrough/sessions/{id}/finish`      - close the browser, build the capture.
* `POST   .../walkthrough/sessions/{id}/save`        - persist it as a project source.
* `DELETE .../walkthrough/sessions/{id}`             - abort and discard.
* `GET    .../walkthrough/sessions/{id}/evidence`    - every observation, as it will be segmented.
* `GET    .../walkthrough/sessions/{id}/screenshots/{name}` - one review screenshot.

**Finish and save are separate on purpose.** The acceptance criteria ask that
captured evidence be *reviewed* before it is submitted for reconstruction, and
a finish that persisted immediately would make that review retrospective. So
`finish` ends the recording and builds the capture in memory, `GET evidence`
shows exactly the claims that would be stored, and `save` is the deliberate
act that writes them. `save` is idempotent per session: a second call returns
the document already written rather than ingesting the same walkthrough twice.

**SSRF.** `POST sessions` refuses a target before any browser starts, using
`app.execution.url_safety` - the same guard, the same operator-configured
allow-list of private hosts, and the same refusal reasons as an execution
dispatch. A browser launched at a URL is a request made from inside the
network, whoever asked for it.

**Error mapping**, through `_handled`, as in `app.api.v1.execution`:

* `NotFoundError` / `SessionNotFound` -> 404
* `SessionLimitReached` / `WalkthroughNotActive` / `WalkthroughNoCapture` -> 409
* `UnsafeWalkthroughTarget` -> 422 (this URL may not be opened)
* `WalkthroughUnavailable` -> 503 (no browser, so nothing was observed)
* `WalkthroughUnresponsive` -> 504 (the session's thread is wedged)
* any other `AppError` -> 422

503 carries the same meaning it does for execution: a walkthrough that could
not open a browser has observed nothing, so it records nothing and says so,
rather than saving an empty source.
"""

import logging
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.errors import AppError, NotFoundError
from app.db import get_db
from app.execution.url_safety import TargetPolicy, unsafe_reason
from app.ingestion import IngestionService, RawInput
from app.ingestion.walkthrough import (
    ActionObservation,
    ScreenObservation,
    observation_metadata,
    render_observation,
)
from app.models import Document, Project
from app.walkthrough.session import (
    SessionState,
    WalkthroughSession,
    session_manager,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["walkthrough"])

DbSession = Annotated[Session, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_settings)]

#: Screenshot filenames the manager mints. Anything else is not ours, and a
#: request for it is a 404 rather than a path traversal to contain.
_SCREENSHOT_NAME = re.compile(r"^screen_\d{3}\.png$")

_ingestion = IngestionService()


class UnsafeWalkthroughTarget(AppError):
    """The URL offered may not be opened by a server-side browser."""

    code = "unsafe_walkthrough_target"
    http_status = 422


class WalkthroughNotFinished(AppError):
    """A finished capture was asked of a session that is still recording."""

    code = "walkthrough_not_finished"
    http_status = 409


# --- request and response shapes -------------------------------------------------


class StartWalkthroughRequest(BaseModel):
    """Where to send the browser, and how to run it."""

    url: str = Field(
        min_length=1,
        max_length=2048,
        description="The page the walkthrough starts on. http or https only.",
    )
    headless: bool = Field(
        default=False,
        description=(
            "Record without a visible window. Defaults to false, because a "
            "walkthrough is a person demonstrating an application and there is "
            "nothing to demonstrate to a window nobody can see. True is for "
            "automated tests."
        ),
    )
    screenshots: bool = Field(
        default=True,
        description=(
            "Capture one screenshot per screen for human review. They are never "
            "part of the stored capture - see app.walkthrough.session."
        ),
    )


class ObservationOut(BaseModel):
    """One observation, as the reviewer sees it and as it will be stored.

    `claim` is the exact text `WalkthroughAdapter` will segment, produced by
    the same `render_observation` the adapter calls - so what a reviewer
    approves is what gets persisted, not a paraphrase of it.
    """

    index: int
    kind: Literal["screen", "action", "navigation"]
    claim: str
    metadata: dict[str, Any]
    screen_key: str | None = None
    url: str | None = None
    #: Navigation only: which screens it joins, and the act that caused it.
    from_screen_key: str | None = None
    to_screen_key: str | None = None
    trigger_index: int | None = None


class WalkthroughEvidenceOut(BaseModel):
    """Everything a finished walkthrough observed."""

    session_id: uuid.UUID
    project_id: uuid.UUID
    start_url: str
    state: str
    capture_version: int
    counts: dict[str, int]
    screens: list[str] = Field(description="Distinct screen keys, in the order first seen.")
    observations: list[ObservationOut]
    screenshots: list[str]
    document_id: uuid.UUID | None = None


class SaveWalkthroughOut(BaseModel):
    """What persisting a walkthrough produced, in `IngestionOut`'s shape."""

    session_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    source_type: str
    adapter: str
    segment_count: int
    segment_ids: list[str]
    already_saved: bool = Field(
        default=False,
        description="True when this session had already been saved and nothing was written again.",
    )


# --- error mapping ----------------------------------------------------------------


def _as_http_error(exc: AppError) -> HTTPException:
    if isinstance(exc, NotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=exc.to_dict())
    code = getattr(exc, "http_status", status.HTTP_422_UNPROCESSABLE_CONTENT)
    return HTTPException(status_code=code, detail=exc.to_dict())


@contextmanager
def _handled(operation: str, project_id: uuid.UUID) -> Iterator[None]:
    """Map this router's failures onto status codes, and log the rest.

    Identical in shape and reasoning to `app.api.v1.execution._handled`: a
    described failure keeps the status its class declares, an already-mapped
    `HTTPException` passes through, and anything else is a defect that is
    logged with a traceback and answered 500 with nothing quoted from the
    exception.
    """
    try:
        yield
    except AppError as exc:
        raise _as_http_error(exc) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "walkthrough %s failed for project %s (%s)",
            operation,
            project_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "code": "walkthrough_internal_error",
                "type": "InternalError",
                "message": (
                    f"the walkthrough {operation} request failed unexpectedly. The cause "
                    "is in the backend log. Any browser this request opened has been closed."
                ),
                "details": {"operation": operation, "project_id": str(project_id)},
            },
        ) from exc


def _require_project(db: Session, project_id: uuid.UUID) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise NotFoundError("no such project", details={"project_id": str(project_id)})
    return project


def _evidence_root(settings: Settings) -> Path:
    """Where review screenshots live, one folder per session.

    Its own directory rather than a corner of the execution runner's: these are
    for a human reviewing a recording, and a runner's case evidence is proof of
    a verdict. A reader should never have to tell the two apart by filename.
    """
    return Path(settings.walkthrough_evidence_dir).resolve()


# --- lifecycle --------------------------------------------------------------------


@router.post(
    "/projects/{project_id}/walkthrough/sessions",
    status_code=status.HTTP_201_CREATED,
    summary="Start recording a walkthrough of a website",
)
def start_walkthrough(
    project_id: uuid.UUID,
    body: StartWalkthroughRequest,
    db: DbSession,
    settings: AppSettings,
) -> dict[str, Any]:
    """Validate the target, then launch a browser for the operator to drive.

    The URL is checked *before* anything is launched, and refused outright if a
    server-side browser must not be sent there. Returns once the browser is up
    and the first screen has been observed, so the status this answers with is
    the truth rather than an optimistic "starting".
    """
    with _handled("start", project_id):
        _require_project(db, project_id)

        url = body.url.strip()
        reason = unsafe_reason(url, TargetPolicy.from_settings(settings))
        if reason is not None:
            raise UnsafeWalkthroughTarget(
                f"this walkthrough cannot be started: {reason}",
                details={"url": url, "reason": reason},
            )

        session = session_manager.start(
            project_id=project_id,
            start_url=url,
            evidence_root=_evidence_root(settings),
            headless=body.headless,
            screenshots=body.screenshots,
            idle_timeout_seconds=float(settings.walkthrough_idle_timeout_seconds),
            max_duration_seconds=float(settings.walkthrough_max_duration_seconds),
        )
        return session.snapshot()


@router.get(
    "/projects/{project_id}/walkthrough/sessions",
    summary="This project's walkthrough sessions, newest first",
)
def list_walkthroughs(
    project_id: uuid.UUID,
    db: DbSession,
) -> dict[str, Any]:
    """Every session this process holds for the project, plus a start suggestion.

    `suggested_url` is the project's own application URL, so the operator does
    not retype what the project already records. It is a suggestion only, and
    is validated like any other URL when a session is actually started.
    """
    with _handled("list", project_id):
        project = _require_project(db, project_id)
        website = project.website
        active = session_manager.active_for_project(project_id)
        return {
            "project_id": str(project_id),
            "sessions": [s.snapshot() for s in session_manager.for_project(project_id)],
            "active_session_id": str(active.session_id) if active else None,
            "suggested_url": website.base_url if website is not None else None,
            "limit": session_manager.max_sessions,
        }


@router.get(
    "/projects/{project_id}/walkthrough/sessions/{session_id}",
    summary="Live status of one walkthrough",
)
def walkthrough_status(
    project_id: uuid.UUID,
    session_id: uuid.UUID,
    db: DbSession,
) -> dict[str, Any]:
    """What the session is doing and what it has observed so far.

    The endpoint a recording screen polls. Reads only, and never touches the
    browser: the counts come from the snapshot the recording thread maintains,
    so polling cannot disturb a recording in progress.
    """
    with _handled("status", project_id):
        _require_project(db, project_id)
        return session_manager.get(session_id, project_id=project_id).snapshot()


@router.post(
    "/projects/{project_id}/walkthrough/sessions/{session_id}/pause",
    summary="Stop observing, without closing the browser",
)
def pause_walkthrough(
    project_id: uuid.UUID,
    session_id: uuid.UUID,
    db: DbSession,
) -> dict[str, Any]:
    """Paused means **not recorded**: acts performed while paused are discarded.

    The browser stays open and usable - that is the point, since an operator
    pauses to sign in, reset a fixture or look something up without that
    appearing in the evidence - but nothing done during the pause reaches the
    capture. See `app.walkthrough.session` for how that is enforced.
    """
    with _handled("pause", project_id):
        _require_project(db, project_id)
        session = session_manager.get(session_id, project_id=project_id)
        session.pause()
        return session.snapshot()


@router.post(
    "/projects/{project_id}/walkthrough/sessions/{session_id}/resume",
    summary="Resume observing",
)
def resume_walkthrough(
    project_id: uuid.UUID,
    session_id: uuid.UUID,
    db: DbSession,
) -> dict[str, Any]:
    with _handled("resume", project_id):
        _require_project(db, project_id)
        session = session_manager.get(session_id, project_id=project_id)
        session.resume()
        return session.snapshot()


@router.post(
    "/projects/{project_id}/walkthrough/sessions/{session_id}/finish",
    summary="Stop recording, close the browser, and build the capture",
)
def finish_walkthrough(
    project_id: uuid.UUID,
    session_id: uuid.UUID,
    db: DbSession,
) -> dict[str, Any]:
    """End the recording and keep what it observed, without persisting it yet.

    A final pump collects any act made just before the request arrived, the
    browser is closed, and the capture is validated and held in memory. Nothing
    is written to the project until `save`, so the operator reviews the
    evidence before it becomes a source.
    """
    with _handled("finish", project_id):
        _require_project(db, project_id)
        session = session_manager.get(session_id, project_id=project_id)
        session.finish()
        if session.state is SessionState.FAILED:
            # The thread already recorded why - a capture that would not
            # validate, a browser that went away mid-recording. Reported as a
            # described failure rather than a snapshot the UI must interpret.
            raise AppError(
                session.error or "the walkthrough could not be finished",
                details={"session_id": str(session_id), "state": session.state.value},
            )
        return session.snapshot()


@router.delete(
    "/projects/{project_id}/walkthrough/sessions/{session_id}",
    summary="Abort a walkthrough and discard what it observed",
)
def abort_walkthrough(
    project_id: uuid.UUID,
    session_id: uuid.UUID,
    db: DbSession,
) -> dict[str, Any]:
    """Close the browser and throw the observations away.

    For a recording that went wrong. Deliberately distinct from `finish`: there
    is no capture afterwards and nothing can be saved, which is what an
    operator who walked through the wrong application wants.
    """
    with _handled("abort", project_id):
        _require_project(db, project_id)
        session = session_manager.get(session_id, project_id=project_id)
        session.abort()
        return session.snapshot()


# --- evidence ---------------------------------------------------------------------


def _observation_out(observation: Any) -> ObservationOut:
    """One observation rendered exactly as the adapter will render it."""
    common = {
        "index": observation.index,
        "kind": observation.kind,
        "claim": render_observation(observation),
        "metadata": observation_metadata(observation),
    }
    if isinstance(observation, ScreenObservation | ActionObservation):
        return ObservationOut(**common, screen_key=observation.screen_key, url=observation.url)
    return ObservationOut(
        **common,
        url=observation.to_url,
        from_screen_key=observation.from_screen_key,
        to_screen_key=observation.to_screen_key,
        trigger_index=observation.trigger_index,
    )


@router.get(
    "/projects/{project_id}/walkthrough/sessions/{session_id}/evidence",
    response_model=WalkthroughEvidenceOut,
    summary="Every observation a finished walkthrough recorded",
)
def walkthrough_evidence(
    project_id: uuid.UUID,
    session_id: uuid.UUID,
    db: DbSession,
) -> WalkthroughEvidenceOut:
    """The capture, in review order, with the claims that will become segments.

    Every entry is machine-observed: the recorder reports what the browser
    reported, and `claim` is produced by template rather than by a model. No row
    here is inferred, and nothing a reviewer sees was written by an AI - which
    is the distinction the rest of the pipeline depends on.
    """
    with _handled("evidence", project_id):
        _require_project(db, project_id)
        session = session_manager.get(session_id, project_id=project_id)
        capture = session_manager.capture_of(session)
        snapshot = session.snapshot()

        seen: list[str] = []
        for observation in capture.observations:
            key = getattr(observation, "screen_key", None)
            if key and key not in seen:
                seen.append(key)

        return WalkthroughEvidenceOut(
            session_id=session.session_id,
            project_id=project_id,
            start_url=capture.start_url,
            state=session.state.value,
            capture_version=capture.capture_version,
            counts=capture.counts(),
            screens=seen,
            observations=[_observation_out(o) for o in capture.observations],
            screenshots=list(snapshot["screenshots"]),
            document_id=_saved_document_id(session),
        )


@router.get(
    "/projects/{project_id}/walkthrough/sessions/{session_id}/screenshots/{name}",
    summary="One review screenshot from a walkthrough",
)
def walkthrough_screenshot(
    project_id: uuid.UUID,
    session_id: uuid.UUID,
    name: str,
    db: DbSession,
) -> FileResponse:
    """Serve a screenshot this session captured, and nothing else.

    The name must be one the manager minted for *this* session. A request for
    any other name is a 404 before a path is built, so there is no traversal to
    contain: `..`, an absolute path and a symlink all fail the pattern rather
    than being resolved and then argued about.
    """
    with _handled("screenshot", project_id):
        _require_project(db, project_id)
        session = session_manager.get(session_id, project_id=project_id)
        if not _SCREENSHOT_NAME.match(name) or name not in session.snapshot()["screenshots"]:
            raise NotFoundError(
                "no such walkthrough screenshot",
                details={"session_id": str(session_id), "name": name},
            )
        target = session.evidence_dir / name
        if not target.is_file():
            raise NotFoundError(
                "that screenshot is no longer on disk",
                details={"session_id": str(session_id), "name": name},
            )
        return FileResponse(
            target,
            media_type="image/png",
            headers={"X-Content-Type-Options": "nosniff"},
        )


# --- persistence ---------------------------------------------------------------------


def _saved_document_id(session: WalkthroughSession) -> uuid.UUID | None:
    """The document this session was saved as, if it has been."""
    raw = session.snapshot().get("document_id")
    return uuid.UUID(raw) if isinstance(raw, str) else None


@router.post(
    "/projects/{project_id}/walkthrough/sessions/{session_id}/save",
    response_model=SaveWalkthroughOut,
    status_code=status.HTTP_201_CREATED,
    summary="Persist a finished walkthrough as a source document",
)
def save_walkthrough(
    project_id: uuid.UUID,
    session_id: uuid.UUID,
    db: DbSession,
) -> SaveWalkthroughOut:
    """Ingest the capture through the ordinary ingestion path.

    The capture is handed to `IngestionService.ingest` as a file named
    `*.walkthrough.json`, which is what the existing `WalkthroughAdapter`
    claims - so a recorded walkthrough and an uploaded capture file become
    segments through exactly the same code, and a walkthrough sits beside a PDF
    in the same project as an ordinary source with its own identity.

    Idempotent per session. A second call returns the document already written
    with `already_saved: true` rather than ingesting the same observations
    twice, because a retried request must not double a project's evidence.
    """
    with _handled("save", project_id):
        _require_project(db, project_id)
        session = session_manager.get(session_id, project_id=project_id)
        if session.state is not SessionState.FINISHED:
            raise WalkthroughNotFinished(
                f"this walkthrough is {session.state.value}; finish it before saving",
                details={"session_id": str(session_id), "state": session.state.value},
            )

        existing = _saved_document_id(session)
        if existing is not None:
            document = db.get(Document, existing)
            if document is not None:
                return SaveWalkthroughOut(
                    session_id=session.session_id,
                    document_id=document.id,
                    filename=document.filename,
                    source_type=str(document.source_type),
                    adapter="walkthrough",
                    segment_count=len(document.segments),
                    segment_ids=[s.segment_id for s in document.segments],
                    already_saved=True,
                )
            # The document was deleted after this session saved it. Saving
            # again is then a new source, not a duplicate of a live one.
            with session._lock:
                session.document_id = None

        result = _ingestion.ingest(
            db,
            project_id=project_id,
            raw=RawInput(
                name=session_manager.capture_filename(session),
                content=session_manager.capture_bytes(session),
                metadata={
                    "input_format": "walkthrough",
                    "walkthrough_session_id": str(session.session_id),
                    # Sanitised, like every other URL this feature reports or
                    # stores: document metadata is persisted and read back.
                    "walkthrough_start_url": session.reported_start_url,
                },
            ),
        )
        db.commit()
        with session._lock:
            session.document_id = str(result.document_id)

        return SaveWalkthroughOut(
            session_id=session.session_id,
            document_id=result.document_id,
            filename=result.filename,
            source_type=result.source_type,
            adapter=result.adapter,
            segment_count=result.segment_count,
            segment_ids=result.segment_ids,
        )
