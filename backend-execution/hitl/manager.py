"""Thread-safe Human-in-the-Loop (HITL) Session Controller & Live Browser Bridge.

Guarantees Playwright sync_api thread affinity: FastAPI WebSocket/HTTP handlers
enqueue raw UI interactions onto ``HitlTransport`` (Redis Pub/Sub + Lists across
containers, or in-memory queues locally); the paused Playwright worker thread
drains and executes deduplicated commands directly on the live Page, streams
ephemeral PNG/JPEG viewports via the transport (never disk), verifies recovery,
and propagates ephemeral authenticated storage_state per (run_id, browser_type).
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from core.logging_config import get_logger
from hitl.transport import get_hitl_transport

logger = get_logger("hitl_manager")


@dataclass
class HitlCommand:
    kind: str  # click | dblclick | type | press | wheel | fill_selector
    x: float = 0.0
    y: float = 0.0
    text: str = ""
    key: str = ""
    selector: str = ""
    delta_y: float = 0.0
    cmd_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_wire_dict(self) -> Dict[str, Any]:
        return {
            "cmd_id": self.cmd_id,
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "text": self.text,
            "key": self.key,
            "selector": self.selector,
            "delta_y": self.delta_y,
        }

    @classmethod
    def from_wire_dict(cls, data: Dict[str, Any]) -> "HitlCommand":
        return cls(
            kind=str(data.get("kind") or "").lower(),
            x=float(data.get("x") or 0.0),
            y=float(data.get("y") or 0.0),
            text=str(data.get("text") or ""),
            key=str(data.get("key") or ""),
            selector=str(data.get("selector") or ""),
            delta_y=float(data.get("delta_y") or 0.0),
            cmd_id=str(data.get("cmd_id") or uuid.uuid4().hex),
        )


@dataclass
class HitlSession:
    session_id: str
    run_id: str
    test_id: str
    browser_type: str
    page_url: str
    intended_url: str
    challenge_kind: str
    status: str = "awaiting_human"  # awaiting_human | verified_resuming | resumed | resume_failed | timed_out | cancelled | failed
    prompt_message: str = ""
    occurred: bool = True
    verification_succeeded: bool = False
    resumed: bool = False
    challenge_transitions: int = 0
    last_error_notice: str = ""
    verification_signals: List[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    resolved_at: Optional[float] = None
    viewport_width: int = 1440
    viewport_height: int = 900
    access_token_hash: str = ""

    # Strictly ephemeral in-memory fields (cleared on resolve; NEVER serialized/logged)
    _command_queue: "queue.Queue[HitlCommand]" = field(default_factory=queue.Queue, repr=False)
    _seen_cmd_ids: Deque[str] = field(default_factory=lambda: deque(maxlen=512), repr=False)
    _cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _frame_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _latest_frame: bytes = field(default=b"", repr=False)
    _frame_seq: int = field(default=0, repr=False)

    def push_command(self, cmd: HitlCommand) -> bool:
        if self.status not in ("awaiting_human", "verified_resuming"):
            return False
        if cmd.cmd_id in self._seen_cmd_ids:
            return False
        self._command_queue.put(cmd)
        try:
            get_hitl_transport().enqueue_command(self.session_id, cmd.to_wire_dict())
        except Exception:
            pass
        return True

    def pop_commands(self, max_items: int = 25) -> List[HitlCommand]:
        cmds: List[HitlCommand] = []
        # Drain transport queue first (covers cross-container API -> Redis -> Worker)
        try:
            wire_items = get_hitl_transport().pop_commands(self.session_id, max_items=max_items)
            for item in wire_items:
                cmd = HitlCommand.from_wire_dict(item)
                if cmd.cmd_id not in self._seen_cmd_ids:
                    self._seen_cmd_ids.append(cmd.cmd_id)
                    cmds.append(cmd)
        except Exception:
            pass

        # Drain any local fallback queue items that were not already delivered via transport
        while len(cmds) < max_items:
            try:
                local_cmd = self._command_queue.get_nowait()
                if local_cmd.cmd_id not in self._seen_cmd_ids:
                    self._seen_cmd_ids.append(local_cmd.cmd_id)
                    cmds.append(local_cmd)
            except queue.Empty:
                break
        return cmds

    def sync_state(self) -> None:
        """Broadcast current public session metadata over distributed transport."""
        try:
            get_hitl_transport().publish_session(
                self.to_public_dict(),
                access_token_hash=self.access_token_hash or None,
            )
        except Exception:
            pass

    def update_frame(self, png_bytes: bytes, content_type: str = "image/png") -> None:
        with self._frame_lock:
            self._latest_frame = png_bytes
            self._frame_seq += 1
            seq = self._frame_seq
        try:
            get_hitl_transport().publish_frame(
                self.session_id,
                png_bytes,
                frame_seq=seq,
                content_type=content_type,
            )
        except Exception:
            pass

    def clear_frame(self) -> None:
        with self._frame_lock:
            self._latest_frame = b""
        try:
            get_hitl_transport().cleanup_session(self.session_id)
        except Exception:
            pass

    def get_frame(self) -> Tuple[int, bytes]:
        with self._frame_lock:
            if self._latest_frame:
                return self._frame_seq, self._latest_frame
        try:
            seq, _, data = get_hitl_transport().get_frame(self.session_id)
            return seq, data
        except Exception:
            return 0, b""

    def request_cancel(self) -> None:
        self._cancel_event.set()
        try:
            get_hitl_transport().cancel_run(self.run_id)
        except Exception:
            pass

    def is_cancelled(self) -> bool:
        if self._cancel_event.is_set():
            return True
        try:
            if get_hitl_transport().is_run_cancelled(self.run_id):
                self._cancel_event.set()
                return True
        except Exception:
            pass
        return False

    def to_public_dict(self) -> Dict[str, Any]:
        """Return safe status metadata with ZERO passwords, OTPs, cookies, or tokens."""
        with self._frame_lock:
            seq = self._frame_seq
        return {
            "session_id": self.session_id,
            "run_id": self.run_id,
            "test_id": self.test_id,
            "browser": self.browser_type,
            "page_url": self.page_url,
            "intended_url": self.intended_url,
            "challenge_kind": self.challenge_kind,
            "prompt_message": self.prompt_message,
            "status": self.status,
            "occurred": self.occurred,
            "verification_succeeded": self.verification_succeeded,
            "resumed": self.resumed,
            "challenge_transitions": self.challenge_transitions,
            "last_error_notice": self.last_error_notice,
            "verification_signals": list(self.verification_signals),
            "viewport": {"width": self.viewport_width, "height": self.viewport_height},
            "frame_seq": seq,
            "viewer_url": f"/hitl/{self.session_id}/viewer",
            "stream_url": f"/hitl/{self.session_id}/stream",
            "started_at": self.started_at,
            "resolved_at": self.resolved_at,
        }


class HitlManager:
    """Process-local session handle registry backed by HitlTransport for cross-container state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, HitlSession] = {}
        self._browser_auth_states: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._live_run_frames: Dict[str, Dict[str, Any]] = {}

    def create_session(
        self,
        *,
        run_id: str,
        test_id: str,
        browser_type: str,
        page_url: str,
        intended_url: str,
        challenge_kind: str,
        prompt_message: str = "",
        access_token_hash: str = "",
    ) -> HitlSession:
        sid = f"hitl_{uuid.uuid4().hex[:12]}"
        sess = HitlSession(
            session_id=sid,
            run_id=run_id,
            test_id=test_id,
            browser_type=browser_type,
            page_url=page_url,
            intended_url=intended_url,
            challenge_kind=challenge_kind,
            prompt_message=prompt_message,
            access_token_hash=access_token_hash,
        )
        with self._lock:
            self._sessions[sid] = sess
        sess.sync_state()
        logger.info(
            "HITL session created",
            extra={"run_id": run_id, "test_id": test_id, "extra_data": {"session_id": sid, "browser": browser_type, "challenge_kind": challenge_kind}},
        )
        return sess

    def get_session(self, session_id: str) -> Optional[HitlSession]:
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self, *, run_id: Optional[str] = None, active_only: bool = False) -> List[HitlSession]:
        with self._lock:
            items = list(self._sessions.values())
        if run_id is not None:
            items = [s for s in items if s.run_id == run_id]
        if active_only:
            items = [s for s in items if s.status in ("awaiting_human", "verified_resuming")]
        return sorted(items, key=lambda s: s.started_at, reverse=True)

    def cancel_run_sessions(self, run_id: str) -> None:
        for s in self.list_sessions(run_id=run_id, active_only=True):
            s.request_cancel()
        try:
            get_hitl_transport().cancel_run(run_id)
        except Exception:
            pass

    def store_ephemeral_browser_state(self, run_id: str, browser_type: str, storage_state: Dict[str, Any]) -> None:
        """Keep authenticated cookies/localStorage strictly in RAM for subsequent tests in the same run/browser."""
        with self._lock:
            self._browser_auth_states[(run_id, browser_type)] = storage_state

    def get_ephemeral_browser_state(self, run_id: str, browser_type: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._browser_auth_states.get((run_id, browser_type))

    def publish_live_run_frame(
        self,
        run_id: str,
        image_bytes: bytes,
        *,
        test_id: str = "",
        step: str = "",
        page_url: str = "",
        browser: str = "chromium",
        content_type: str = "image/jpeg",
    ) -> int:
        """Keep only the latest non-auth viewport frame in RAM per active run."""
        if not run_id or not image_bytes:
            return 0
        with self._lock:
            prev = self._live_run_frames.get(run_id)
            seq = (int(prev["seq"]) + 1) if prev else 1
            self._live_run_frames[run_id] = {
                "seq": seq,
                "test_id": test_id,
                "step": step,
                "page_url": page_url[:512],
                "browser": browser,
                "content_type": content_type,
                "image_bytes": bytes(image_bytes),
                "updated_at": time.time(),
            }
            if len(self._live_run_frames) > 12:
                oldest = min(
                    self._live_run_frames.items(),
                    key=lambda kv: float(kv[1].get("updated_at") or 0.0),
                )[0]
                if oldest != run_id:
                    self._live_run_frames.pop(oldest, None)
            return seq

    def get_live_run_frame(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._live_run_frames.get(run_id)
            return dict(entry) if entry is not None else None

    def get_live_run_frame_meta(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._live_run_frames.get(run_id)
            if entry is None:
                return None
            return {
                "seq": entry["seq"],
                "test_id": entry["test_id"],
                "step": entry["step"],
                "page_url": entry["page_url"],
                "browser": entry["browser"],
                "updated_at": entry["updated_at"],
            }

    def clear_run_ephemeral_state(self, run_id: str) -> None:
        with self._lock:
            for key in [k for k in self._browser_auth_states if k[0] == run_id]:
                self._browser_auth_states.pop(key, None)
            for s in self._sessions.values():
                if s.run_id == run_id:
                    s.clear_frame()
        try:
            get_hitl_transport().cleanup_run(run_id)
        except Exception:
            pass


_manager_lock = threading.Lock()
_hitl_manager: Optional[HitlManager] = None


def get_hitl_manager() -> HitlManager:
    global _hitl_manager
    with _manager_lock:
        if _hitl_manager is None:
            _hitl_manager = HitlManager()
        return _hitl_manager
