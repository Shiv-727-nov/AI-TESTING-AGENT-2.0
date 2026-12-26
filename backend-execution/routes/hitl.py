"""Human-in-the-Loop (HITL) Live Browser Viewer, Distributed WebSocket Stream & Input Routes."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import uuid
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Header, HTTPException, Query, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from core.logging_config import get_logger
from db import repository
from hitl.manager import HitlCommand, get_hitl_manager
from hitl.transport import (
    HITL_TICKET_TTL_SECONDS,
    extract_capability_token,
    get_hitl_transport,
    hash_capability_token,
    issue_hitl_ticket,
    redeem_hitl_ticket,
    verify_capability_token,
)

logger = get_logger("hitl_routes")
router = APIRouter(prefix="/hitl", tags=["hitl"])

_ACTIVE_STATES = {"awaiting_human", "verified_resuming"}


class HitlInputRequest(BaseModel):
    kind: str = Field(description="click | dblclick | type | press | wheel | focus_click | fill_selector")
    x: float = 0.0
    y: float = 0.0
    text: str = ""
    key: str = ""
    selector: str = ""
    delta_y: float = 0.0
    cmd_id: Optional[str] = None


def _load_session_and_hash(session_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Fetch public session state + SHA-256 capability hash without requiring shared worker RAM."""
    transport = get_hitl_transport()
    sess_dict = transport.get_session(session_id)
    auth_hash = transport.get_session_auth_hash(session_id)

    if sess_dict is None:
        local = get_hitl_manager().get_session(session_id)
        if local is not None:
            sess_dict = local.to_public_dict()
            auth_hash = auth_hash or local.access_token_hash or None

    if sess_dict is None:
        sess_dict = repository.get_hitl_session_db(session_id)

    if not auth_hash:
        auth_hash = repository.get_hitl_session_capability_hash(session_id)

    return sess_dict, auth_hash


def _token_grants_session(token: Optional[str], session_id: str) -> Optional[Dict[str, Any]]:
    """The session's public state when `token` opens it, else None."""
    sess_dict, auth_hash = _load_session_and_hash(session_id)
    if sess_dict is None or not verify_capability_token(token, auth_hash):
        return None
    run_id = sess_dict.get("run_id")
    if run_id and repository.is_hitl_capability_expired(str(run_id)):
        return None  # the run's HITL token has expired (R-R7)
    return sess_dict


def _require_session_access(
    session_id: str,
    *,
    header_token: Optional[str] = None,
    authorization: Optional[str] = None,
) -> Dict[str, Any]:
    token = extract_capability_token(header_token=header_token, authorization=authorization)
    if not token:
        raise HTTPException(status_code=401, detail="Missing HITL capability token.")

    sess_dict = _token_grants_session(token, session_id)
    if sess_dict is None:
        # Uniform 403 prevents session_id enumeration/guessing attacks.
        raise HTTPException(status_code=403, detail="Invalid HITL capability token or inaccessible session.")
    return sess_dict


@router.get("/sessions")
def list_hitl_sessions(
    run_id: Optional[str] = None,
    active_only: bool = False,
    x_hitl_token: Optional[str] = Header(default=None, alias="X-HITL-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> Dict[str, Any]:
    """List authorized HITL sessions (metadata only; never includes secrets or tokens)."""
    presented = extract_capability_token(
        header_token=x_hitl_token,
        authorization=authorization,
    )
    if not presented:
        raise HTTPException(status_code=401, detail="Missing HITL capability token.")

    transport = get_hitl_transport()
    if run_id:
        expected_hash = repository.get_run_hitl_capability_hash(run_id)
        if not verify_capability_token(presented, expected_hash):
            raise HTTPException(status_code=403, detail="Invalid HITL capability token for run.")

    presented_digest = hash_capability_token(presented)
    merged: Dict[str, Dict[str, Any]] = {}
    for row in transport.list_sessions(run_id=run_id, active_only=active_only):
        sid = row["session_id"]
        if run_id or transport.get_session_auth_hash(sid) == presented_digest:
            merged[sid] = row

    mgr = get_hitl_manager()
    for local in mgr.list_sessions(run_id=run_id, active_only=active_only):
        if run_id or local.access_token_hash == presented_digest:
            merged.setdefault(local.session_id, local.to_public_dict())

    if not run_id:
        # A token whose run has expired opens nothing (R-R7).
        merged = {
            sid: row
            for sid, row in merged.items()
            if not (row.get("run_id") and repository.is_hitl_capability_expired(str(row["run_id"])))
        }

    if run_id and not active_only:
        for db_row in repository.list_hitl_sessions_db(run_id):
            merged.setdefault(db_row["session_id"], db_row)

    return {"sessions": list(merged.values())}


@router.get("/{session_id}")
def get_hitl_session(
    session_id: str,
    x_hitl_token: Optional[str] = Header(default=None, alias="X-HITL-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> Dict[str, Any]:
    return _require_session_access(
        session_id,
        header_token=x_hitl_token,
        authorization=authorization,
    )


@router.get("/{session_id}/frame")
def get_hitl_viewport_frame(
    session_id: str,
    x_hitl_token: Optional[str] = Header(default=None, alias="X-HITL-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> Response:
    sess = _require_session_access(
        session_id,
        header_token=x_hitl_token,
        authorization=authorization,
    )
    if sess.get("status") not in _ACTIVE_STATES:
        raise HTTPException(status_code=410, detail=f"HITL session already resolved ({sess.get('status')}).")

    try:
        seq, ct, frame = get_hitl_transport().get_frame(session_id)
        if not frame:
            local = get_hitl_manager().get_session(session_id)
            if local is not None:
                seq, frame = local.get_frame()
                ct = "image/png"
    except Exception:
        frame = None
        seq = 0
        ct = None
    if not frame:
        return Response(
            status_code=status.HTTP_204_NO_CONTENT,
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
    return Response(
        content=frame,
        media_type=ct or "image/png",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "X-Frame-Seq": str(seq)},
    )


@router.post("/{session_id}/input")
def send_hitl_input(
    session_id: str,
    payload: HitlInputRequest,
    x_hitl_token: Optional[str] = Header(default=None, alias="X-HITL-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> Dict[str, Any]:
    """Forward real interactive mouse/keyboard input via HitlTransport (never logs text/keys)."""
    sess = _require_session_access(
        session_id,
        header_token=x_hitl_token,
        authorization=authorization,
    )
    if sess.get("status") not in _ACTIVE_STATES:
        raise HTTPException(status_code=409, detail=f"HITL session is no longer paused ({sess.get('status')}).")

    cmd = HitlCommand(
        kind=payload.kind.strip().lower(),
        x=payload.x,
        y=payload.y,
        text=payload.text,
        key=payload.key,
        selector=payload.selector,
        delta_y=payload.delta_y,
        cmd_id=(payload.cmd_id or uuid.uuid4().hex).strip(),
    )
    accepted = get_hitl_transport().enqueue_command(session_id, cmd.to_wire_dict())
    local = get_hitl_manager().get_session(session_id)
    if accepted and local is not None:
        # Local worker drains transport first; no double push needed if transport handled it
        pass
    return {
        "accepted": accepted,
        "cmd_id": cmd.cmd_id,
        "session_id": session_id,
        "status": sess.get("status"),
    }


@router.websocket("/{session_id}/stream")
async def hitl_stream(websocket: WebSocket, session_id: str) -> None:
    """Bidirectional WebSocket streaming live viewport frames across containers via HitlTransport."""
    # Header token for programmatic clients. A browser WebSocket cannot set
    # headers, so the viewer page passes a one-time `?ticket=` instead; the
    # capability token itself is never accepted in the URL (R-R7).
    presented = extract_capability_token(
        header_token=websocket.headers.get("x-hitl-token"),
        authorization=websocket.headers.get("authorization"),
    )
    ticket = websocket.query_params.get("ticket")
    if not presented and not ticket:
        await websocket.close(code=4401, reason="Missing HITL capability token")
        return

    if presented:
        sess_dict = _token_grants_session(presented, session_id)
    else:
        sess_dict = _load_session_and_hash(session_id)[0] if redeem_hitl_ticket(ticket, session_id, "stream") else None
    if sess_dict is None:
        await websocket.close(code=4403, reason="Invalid HITL capability token")
        return

    await websocket.accept()
    transport = get_hitl_transport()
    loop = asyncio.get_running_loop()
    event_queue: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue(maxsize=64)
    stop_event = threading.Event()

    def _enqueue_from_thread(item: Dict[str, Any]) -> None:
        if event_queue.full():
            try:
                event_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            event_queue.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def _pubsub_worker() -> None:
        try:
            for ev in transport.subscribe_events(session_id, stop_event=stop_event, timeout_seconds=0.35):
                if stop_event.is_set():
                    break
                loop.call_soon_threadsafe(_enqueue_from_thread, ev)
        except Exception as exc:
            logger.warning(
                "HITL stream bridge terminated",
                extra={"extra_data": {"session_id": session_id, "error": type(exc).__name__}},
            )

    sub_thread = threading.Thread(
        target=_pubsub_worker,
        name=f"hitl-ws-{session_id[:10]}",
        daemon=True,
    )
    sub_thread.start()

    async def sender_loop() -> None:
        # Send immediate initial state + latest frame snapshot (important for reconnects & InMemory)
        latest_sess = transport.get_session(session_id) or sess_dict
        seq, _ct, frame = transport.get_frame(session_id)
        last_seq = -1
        if frame:
            last_seq = seq
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "frame",
                        "frame_seq": seq,
                        "image_b64": base64.b64encode(frame).decode("ascii"),
                        "session": latest_sess,
                    }
                )
            )
        else:
            await websocket.send_text(json.dumps({"type": "status", "session": latest_sess}))

        while not stop_event.is_set():
            ev = await event_queue.get()
            kind = ev.get("event")
            current_sess = transport.get_session(session_id) or latest_sess
            latest_sess = current_sess

            if kind == "frame":
                ev_seq = int(ev.get("frame_seq") or 0)
                if ev_seq > last_seq and ev.get("image_b64"):
                    last_seq = ev_seq
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "frame",
                                "frame_seq": ev_seq,
                                "image_b64": ev["image_b64"],
                                "session": current_sess,
                            }
                        )
                    )
            elif kind == "state":
                latest_sess = ev.get("session") or current_sess
                await websocket.send_text(json.dumps({"type": "status", "session": latest_sess}))
            else:
                # Heartbeat also pushes fresh status cleanly
                await websocket.send_text(json.dumps({"type": "status", "session": current_sess}))

            if latest_sess and latest_sess.get("status") not in _ACTIVE_STATES:
                break

    async def receiver_loop() -> None:
        while not stop_event.is_set():
            raw = await websocket.receive_text()
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("kind"):
                cmd = HitlCommand(
                    kind=str(data.get("kind")).strip().lower(),
                    x=float(data.get("x") or 0.0),
                    y=float(data.get("y") or 0.0),
                    text=str(data.get("text") or ""),
                    key=str(data.get("key") or ""),
                    selector=str(data.get("selector") or ""),
                    delta_y=float(data.get("delta_y") or 0.0),
                    cmd_id=str(data.get("cmd_id") or uuid.uuid4().hex).strip(),
                )
                transport.enqueue_command(session_id, cmd.to_wire_dict())

    send_task = asyncio.create_task(sender_loop())
    recv_task = asyncio.create_task(receiver_loop())
    try:
        done, pending = await asyncio.wait(
            [send_task, recv_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in done:
            _ = task.exception()
    except WebSocketDisconnect:
        pass
    finally:
        stop_event.set()
        send_task.cancel()
        recv_task.cancel()


@router.post("/{session_id}/viewer-ticket")
def issue_viewer_ticket(
    session_id: str,
    x_hitl_token: Optional[str] = Header(default=None, alias="X-HITL-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> Dict[str, Any]:
    """Exchange the HITL token (header) for a one-time viewer link (R-R7).

    A person opens the viewer by following a link, and a link cannot carry a
    header. The ticket in it works once and for HITL_TICKET_TTL_SECONDS.
    """
    _require_session_access(session_id, header_token=x_hitl_token, authorization=authorization)
    ticket = issue_hitl_ticket(session_id, "viewer")
    return {
        "ticket": ticket,
        "expires_in": HITL_TICKET_TTL_SECONDS,
        "viewer_url": f"/hitl/{session_id}/viewer?ticket={ticket}",
    }


@router.get("/{session_id}/viewer", response_class=HTMLResponse)
def hitl_interactive_viewer(
    session_id: str,
    x_hitl_token: Optional[str] = Header(default=None, alias="X-HITL-Token"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    ticket: Optional[str] = Query(default=None),
) -> HTMLResponse:
    """Self-contained interactive live browser console for manual tester password/OTP entry.

    Opened with the HITL token in a header, or with a one-time `?ticket=` from
    POST /hitl/{session_id}/viewer-ticket. The page gets its own one-time
    ticket for the WebSocket; the capability token is never put in the page.
    """
    if extract_capability_token(header_token=x_hitl_token, authorization=authorization):
        sess = _require_session_access(session_id, header_token=x_hitl_token, authorization=authorization)
    elif ticket:
        sess_dict = _load_session_and_hash(session_id)[0] if redeem_hitl_ticket(ticket, session_id, "viewer") else None
        if sess_dict is None:
            raise HTTPException(status_code=403, detail="Invalid, used or expired HITL viewer ticket.")
        sess = sess_dict
    else:
        raise HTTPException(status_code=401, detail="Missing HITL capability token.")
    stream_ticket = issue_hitl_ticket(session_id, "stream")
    vp = sess.get("viewport") or {"width": 1440, "height": 900}
    vp_w = int(vp.get("width") or 1440)
    vp_h = int(vp.get("height") or 900)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Perigee HITL Browser Verification Console ({session_id})</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }}
  .bar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; background: #1e293b; padding: 12px 16px; border-radius: 10px; margin-bottom: 14px; border: 1px solid #334155; }}
  .badge {{ padding: 4px 10px; border-radius: 9999px; font-weight: 700; font-size: 12px; background: #92400e; color: #fde68a; }}
  .badge.ok {{ background: #065f46; color: #34d399; }}
  .badge.err {{ background: #991b1b; color: #fecaca; }}
  .controls {{ display: flex; gap: 8px; align-items: center; margin-bottom: 10px; flex-wrap: wrap; }}
  input[type=password], input[type=text] {{ background: #020617; color: #f8fafc; border: 1px solid #475569; padding: 7px 10px; border-radius: 6px; }}
  button {{ background: #0284c7; color: #fff; border: none; padding: 7px 12px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  #screen {{ width: 100%; max-width: 1280px; border: 2px solid #38bdf8; border-radius: 8px; cursor: crosshair; display: block; background: #020617; }}
  #notice {{ color: #fbbf24; font-size: 13px; margin: 6px 0; min-height: 18px; }}
</style>
</head>
<body>
  <div class="bar">
    <div>
      <strong>Perigee Live Browser Verification</strong> |
      Session: <code>{session_id}</code> |
      Challenge: <code id="kind">{sess.get("challenge_kind", "auth")}</code> |
      Browser: <code>{sess.get("browser", "chromium")}</code>
    </div>
    <div id="statusBadge" class="badge">AWAITING HUMAN VERIFICATION (Auto-Resumes on Success)</div>
  </div>
  <div id="notice">Click directly on an input in the live browser view and type, or use Masked Secret Entry below. No Resume button is required.</div>
  <div class="controls">
    <input id="secretBox" type="password" placeholder="Masked password / OTP input (click field first)" autocomplete="off" />
    <button onclick="sendSecret()">Type Into Focused Field</button>
    <button onclick="sendKey('Enter')">Press Enter</button>
    <button onclick="sendKey('Tab')">Press Tab</button>
  </div>
  <img id="screen" alt="Live paused browser viewport" tabindex="0" />
<script>
const sid = {json.dumps(session_id)};
const streamTicket = {json.dumps(stream_ticket)};
const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
const ws = new WebSocket(`${{proto}}//${{location.host}}/hitl/${{sid}}/stream?ticket=${{encodeURIComponent(streamTicket)}}`);
const img = document.getElementById('screen');
const badge = document.getElementById('statusBadge');
const kindEl = document.getElementById('kind');
const notice = document.getElementById('notice');

function makeCmdId() {{
  return (crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now()) + '-' + Math.random().toString(16).slice(2);
}}

ws.onmessage = (ev) => {{
  const msg = JSON.parse(ev.data);
  if (msg.type === 'frame' && msg.image_b64) {{
    img.src = 'data:image/png;base64,' + msg.image_b64;
  }}
  if (msg.session) {{
    kindEl.textContent = msg.session.challenge_kind;
    if (msg.session.last_error_notice) {{
      notice.textContent = msg.session.last_error_notice;
    }}
    if (msg.session.status === 'verified_resuming') {{
      badge.className = 'badge';
      badge.textContent = 'VERIFIED - CONTINUING EXECUTION...';
    }} else if (msg.session.status === 'resumed') {{
      badge.className = 'badge ok';
      badge.textContent = 'VERIFIED & AUTOMATICALLY RESUMED';
      notice.textContent = 'Authentication verified. Test execution resumed automatically.';
    }} else if (msg.session.status !== 'awaiting_human') {{
      badge.className = 'badge err';
      badge.textContent = msg.session.status.toUpperCase();
    }}
  }}
}};

img.addEventListener('click', (e) => {{
  const rect = img.getBoundingClientRect();
  const x = (e.clientX - rect.left) * ({vp_w} / rect.width);
  const y = (e.clientY - rect.top) * ({vp_h} / rect.height);
  ws.send(JSON.stringify({{ cmd_id: makeCmdId(), kind: 'click', x, y }}));
  img.focus();
}});

img.addEventListener('keydown', (e) => {{
  e.preventDefault();
  if (e.key.length === 1) {{
    ws.send(JSON.stringify({{ cmd_id: makeCmdId(), kind: 'type', text: e.key }}));
  }} else {{
    ws.send(JSON.stringify({{ cmd_id: makeCmdId(), kind: 'press', key: e.key }}));
  }}
}});

function sendSecret() {{
  const box = document.getElementById('secretBox');
  if (box.value) {{
    ws.send(JSON.stringify({{ cmd_id: makeCmdId(), kind: 'type', text: box.value }}));
    box.value = '';
  }}
}}
function sendKey(k) {{
  ws.send(JSON.stringify({{ cmd_id: makeCmdId(), kind: 'press', key: k }}));
}}
</script>
</body>
</html>"""
    return HTMLResponse(
        content=html_doc,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )
