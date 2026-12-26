"""Distributed HITL messaging & capability-token security transport.

Supports two interchangeable backends behind a unified interface:
1. ``RedisHitlTransport`` when ``REDIS_URL`` is configured (multi-container API <-> Worker).
2. ``InMemoryHitlTransport`` when ``REDIS_URL`` is empty (single-process local/dev runs).

All session metadata, live viewport frames, tester interaction commands, and
cancellation signals cross container boundaries exclusively via this transport
without sharing Python memory between API and worker processes.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import queue
import secrets
import threading
import time
import uuid
from collections import deque
from typing import Any, Deque, Dict, Iterator, List, Optional, Set, Tuple

from core.logging_config import get_logger
from core.settings import get_settings

try:  # pragma: no cover - optional runtime import check
    import redis
    from redis.exceptions import RedisError
except Exception:  # pragma: no cover
    redis = None  # type: ignore[assignment]

    class RedisError(Exception):
        pass


logger = get_logger("hitl_transport")

_ACTIVE_STATUSES = {"awaiting_human", "verified_resuming"}
_MAX_SEEN_CMDS = 512


def generate_capability_token() -> str:
    """Create a cryptographically strong, unguessable HITL capability token."""
    return secrets.token_urlsafe(32)


def hash_capability_token(token: str) -> str:
    """Hash a capability token with SHA-256 (only digests are persisted or cached)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_capability_token(candidate: Optional[str], expected_hash: Optional[str]) -> bool:
    """Constant-time verification of a bearer/header/query capability token."""
    if not candidate or not expected_hash:
        return False
    digest = hash_capability_token(candidate.strip())
    return hmac.compare_digest(digest, expected_hash.strip())


def extract_capability_token(
    *,
    header_token: Optional[str] = None,
    authorization: Optional[str] = None,
) -> Optional[str]:
    """Extract capability token from X-HITL-Token or Authorization: Bearer.

    Never from the query string (R-R7): URLs end up in access logs, proxy logs
    and browser history. A browser page or WebSocket that cannot set headers
    uses a short-lived one-time ticket instead (`issue_hitl_ticket`).
    """
    if header_token and header_token.strip():
        return header_token.strip()
    if authorization and authorization.strip().lower().startswith("bearer "):
        tok = authorization.strip()[7:].strip()
        if tok:
            return tok
    return None


#: Lifetime of a one-time HITL viewer / stream ticket.
HITL_TICKET_TTL_SECONDS = 60


def issue_hitl_ticket(session_id: str, purpose: str, ttl_seconds: int = HITL_TICKET_TTL_SECONDS) -> str:
    """A one-time, short-lived ticket for one session and one purpose ("viewer" or "stream").

    Only its SHA-256 digest is stored; redeeming it deletes it.
    """
    ticket = secrets.token_urlsafe(24)
    get_hitl_transport().store_ticket(
        hash_capability_token(ticket),
        {"session_id": session_id, "purpose": purpose},
        ttl_seconds=ttl_seconds,
    )
    return ticket


def redeem_hitl_ticket(ticket: Optional[str], session_id: str, purpose: str) -> bool:
    """Consume a ticket; True only once, and only for the session and purpose it was issued for."""
    if not ticket or not ticket.strip():
        return False
    payload = get_hitl_transport().consume_ticket(hash_capability_token(ticket.strip()))
    if not payload:
        return False
    return (
        hmac.compare_digest(str(payload.get("session_id") or ""), session_id)
        and payload.get("purpose") == purpose
    )


def _strip_internal_fields(payload: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(payload)
    cleaned.pop("access_token_hash", None)
    return cleaned


class HitlTransport:
    """Abstract interface for cross-process / multi-container HITL state & messaging."""

    backend_name: str = "base"

    def ping(self) -> bool:
        return True

    def publish_session(
        self,
        session_dict: Dict[str, Any],
        *,
        access_token_hash: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        raise NotImplementedError

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def get_session_auth_hash(self, session_id: str) -> Optional[str]:
        raise NotImplementedError

    def list_sessions(
        self,
        *,
        run_id: Optional[str] = None,
        active_only: bool = False,
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def publish_frame(
        self,
        session_id: str,
        image_bytes: bytes,
        *,
        frame_seq: int,
        content_type: str = "image/png",
        ttl_seconds: Optional[int] = None,
    ) -> None:
        raise NotImplementedError

    def get_frame(self, session_id: str) -> Tuple[int, str, bytes]:
        raise NotImplementedError

    def enqueue_command(
        self,
        session_id: str,
        cmd: Dict[str, Any],
        *,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        raise NotImplementedError

    def pop_commands(self, session_id: str, max_items: int = 25) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def cancel_run(self, run_id: str, *, ttl_seconds: Optional[int] = None) -> None:
        raise NotImplementedError

    def is_run_cancelled(self, run_id: str) -> bool:
        raise NotImplementedError

    def subscribe_events(
        self,
        session_id: str,
        *,
        stop_event: Optional[threading.Event] = None,
        timeout_seconds: float = 0.5,
    ) -> Iterator[Dict[str, Any]]:
        raise NotImplementedError

    def cleanup_session(self, session_id: str) -> None:
        raise NotImplementedError

    def cleanup_run(self, run_id: str) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def store_ticket(self, ticket_hash: str, payload: Dict[str, Any], *, ttl_seconds: int) -> None:
        raise NotImplementedError

    def consume_ticket(self, ticket_hash: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError


class InMemoryHitlTransport(HitlTransport):
    """Single-process transport fallback used when REDIS_URL is unconfigured."""

    backend_name: str = "memory"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._auth_hashes: Dict[str, str] = {}
        self._frames: Dict[str, Tuple[int, str, bytes]] = {}
        self._cmds: Dict[str, Deque[Dict[str, Any]]] = {}
        self._seen_cmds: Dict[str, Deque[str]] = {}
        self._cancelled_runs: Set[str] = set()
        self._subscribers: Dict[str, List["queue.Queue[Dict[str, Any]]"]] = {}
        self._tickets: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def store_ticket(self, ticket_hash: str, payload: Dict[str, Any], *, ttl_seconds: int) -> None:
        now = time.time()
        with self._lock:
            for key in [k for k, (exp, _) in self._tickets.items() if exp <= now]:
                self._tickets.pop(key, None)
            self._tickets[ticket_hash] = (now + max(1, int(ttl_seconds)), dict(payload))

    def consume_ticket(self, ticket_hash: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._tickets.pop(ticket_hash, None)
        if item is None or item[0] <= time.time():
            return None
        return item[1]

    def _notify(self, session_id: str, event: Dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(session_id, []))
        for q in subs:
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                q.put_nowait(event)
            except Exception:
                pass

    def publish_session(
        self,
        session_dict: Dict[str, Any],
        *,
        access_token_hash: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        sid = str(session_dict["session_id"])
        clean = _strip_internal_fields(session_dict)
        with self._lock:
            self._sessions[sid] = clean
            if access_token_hash:
                self._auth_hashes[sid] = access_token_hash
        self._notify(sid, {"event": "state", "session": clean})

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._sessions.get(session_id)
            return dict(item) if item is not None else None

    def get_session_auth_hash(self, session_id: str) -> Optional[str]:
        with self._lock:
            return self._auth_hashes.get(session_id)

    def list_sessions(
        self,
        *,
        run_id: Optional[str] = None,
        active_only: bool = False,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = [dict(v) for v in self._sessions.values()]
        if run_id is not None:
            items = [s for s in items if s.get("run_id") == run_id]
        if active_only:
            items = [s for s in items if s.get("status") in _ACTIVE_STATUSES]
        return sorted(items, key=lambda s: float(s.get("started_at") or 0.0), reverse=True)

    def publish_frame(
        self,
        session_id: str,
        image_bytes: bytes,
        *,
        frame_seq: int,
        content_type: str = "image/png",
        ttl_seconds: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._frames[session_id] = (int(frame_seq), content_type, bytes(image_bytes))
        self._notify(
            session_id,
            {
                "event": "frame",
                "session_id": session_id,
                "frame_seq": int(frame_seq),
                "content_type": content_type,
                "image_b64": base64.b64encode(image_bytes).decode("ascii"),
            },
        )

    def get_frame(self, session_id: str) -> Tuple[int, str, bytes]:
        with self._lock:
            return self._frames.get(session_id, (0, "image/png", b""))

    def enqueue_command(
        self,
        session_id: str,
        cmd: Dict[str, Any],
        *,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None and sess.get("status") not in _ACTIVE_STATUSES:
                return False
            cmd_copy = dict(cmd)
            cmd_id = str(cmd_copy.get("cmd_id") or uuid.uuid4().hex)
            cmd_copy["cmd_id"] = cmd_id
            seen = self._seen_cmds.setdefault(session_id, deque(maxlen=_MAX_SEEN_CMDS))
            q = self._cmds.setdefault(session_id, deque())
            if cmd_id in seen or any(c.get("cmd_id") == cmd_id for c in q):
                return False
            q.append(cmd_copy)
            return True

    def pop_commands(self, session_id: str, max_items: int = 25) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with self._lock:
            q = self._cmds.get(session_id)
            if not q:
                return out
            seen = self._seen_cmds.setdefault(session_id, deque(maxlen=_MAX_SEEN_CMDS))
            while q and len(out) < max_items:
                item = q.popleft()
                cid = str(item.get("cmd_id") or "")
                if cid and cid in seen:
                    continue
                if cid:
                    seen.append(cid)
                out.append(item)
        return out

    def cancel_run(self, run_id: str, *, ttl_seconds: Optional[int] = None) -> None:
        with self._lock:
            self._cancelled_runs.add(run_id)
            matching = [s for s in self._sessions.values() if s.get("run_id") == run_id]
        for sess in matching:
            self._notify(str(sess["session_id"]), {"event": "cancel", "run_id": run_id})

    def is_run_cancelled(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._cancelled_runs

    def subscribe_events(
        self,
        session_id: str,
        *,
        stop_event: Optional[threading.Event] = None,
        timeout_seconds: float = 0.5,
    ) -> Iterator[Dict[str, Any]]:
        q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=32)
        with self._lock:
            self._subscribers.setdefault(session_id, []).append(q)
        try:
            while stop_event is None or not stop_event.is_set():
                try:
                    yield q.get(timeout=timeout_seconds)
                except queue.Empty:
                    yield {"event": "heartbeat"}
        finally:
            with self._lock:
                subs = self._subscribers.get(session_id, [])
                if q in subs:
                    subs.remove(q)

    def cleanup_session(self, session_id: str) -> None:
        with self._lock:
            self._frames.pop(session_id, None)
            self._cmds.pop(session_id, None)
            self._seen_cmds.pop(session_id, None)

    def cleanup_run(self, run_id: str) -> None:
        with self._lock:
            self._cancelled_runs.discard(run_id)
            for sid, sess in list(self._sessions.items()):
                if sess.get("run_id") == run_id:
                    self._frames.pop(sid, None)
                    self._cmds.pop(sid, None)
                    self._seen_cmds.pop(sid, None)

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._auth_hashes.clear()
            self._frames.clear()
            self._cmds.clear()
            self._seen_cmds.clear()
            self._cancelled_runs.clear()
            self._subscribers.clear()
            self._tickets.clear()


class RedisHitlTransport(HitlTransport):
    """Redis Pub/Sub + key/list transport enabling separate API & worker containers."""

    backend_name: str = "redis"

    def __init__(self, redis_url: str, *, key_prefix: str = "perigee:hitl", ttl_seconds: int = 900) -> None:
        if redis is None:
            raise RuntimeError("redis package is required for RedisHitlTransport.")
        self.redis_url = redis_url
        self.key_prefix = key_prefix.rstrip(":")
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._client_lock = threading.Lock()
        self._client: Optional[Any] = None

    def _get_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                self._client = redis.Redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=2.0,
                    socket_timeout=3.0,
                    retry_on_timeout=True,
                )
            return self._client

    def _reset_client(self) -> None:
        with self._client_lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None

    def _with_retry(self, fn: Any) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                return fn(self._get_client())
            except (RedisError, OSError) as exc:
                last_exc = exc
                logger.warning(
                    "Redis HITL transport transient failure; reconnecting",
                    extra={"extra_data": {"attempt": attempt + 1, "error": type(exc).__name__}},
                )
                self._reset_client()
        if last_exc is not None:
            raise last_exc
        return None

    def _k_session(self, sid: str) -> str:
        return f"{self.key_prefix}:session:{sid}"

    def _k_active(self) -> str:
        return f"{self.key_prefix}:active"

    def _k_run_sessions(self, run_id: str) -> str:
        return f"{self.key_prefix}:run_sessions:{run_id}"

    def _k_frame(self, sid: str) -> str:
        return f"{self.key_prefix}:frame:{sid}"

    def _k_events(self, sid: str) -> str:
        return f"{self.key_prefix}:events:{sid}"

    def _k_cmds(self, sid: str) -> str:
        return f"{self.key_prefix}:cmds:{sid}"

    def _k_queued_cmds(self, sid: str) -> str:
        return f"{self.key_prefix}:queued_cmds:{sid}"

    def _k_seen_cmds(self, sid: str) -> str:
        return f"{self.key_prefix}:seen_cmds:{sid}"

    def _k_ticket(self, ticket_hash: str) -> str:
        return f"{self.key_prefix}:ticket:{ticket_hash}"

    def store_ticket(self, ticket_hash: str, payload: Dict[str, Any], *, ttl_seconds: int) -> None:
        raw = json.dumps(payload)
        self._with_retry(lambda c: c.set(self._k_ticket(ticket_hash), raw, ex=max(1, int(ttl_seconds))))

    def consume_ticket(self, ticket_hash: str) -> Optional[Dict[str, Any]]:
        key = self._k_ticket(ticket_hash)
        raw = self._with_retry(lambda c: c.get(key))
        # Only the caller whose DEL removed the key may use it: one-time even
        # when two API replicas race for the same ticket.
        if not raw or not self._with_retry(lambda c: c.delete(key)):
            return None
        try:
            payload = json.loads(raw)
        except ValueError:
            return None
        return payload if isinstance(payload, dict) else None

    def _k_cancel(self, run_id: str) -> str:
        return f"{self.key_prefix}:run_cancel:{run_id}"

    def ping(self) -> bool:
        try:
            return bool(self._with_retry(lambda c: c.ping()))
        except Exception:
            return False

    def publish_session(
        self,
        session_dict: Dict[str, Any],
        *,
        access_token_hash: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        sid = str(session_dict["session_id"])
        run_id = str(session_dict["run_id"])
        ttl = max(60, int(ttl_seconds or self.ttl_seconds))
        stored = dict(session_dict)
        if access_token_hash:
            stored["access_token_hash"] = access_token_hash
        else:
            existing_hash = self.get_session_auth_hash(sid)
            if existing_hash:
                stored["access_token_hash"] = existing_hash

        clean = _strip_internal_fields(stored)
        encoded_stored = json.dumps(stored, ensure_ascii=True)
        event_msg = json.dumps({"event": "state", "session": clean}, ensure_ascii=True)

        def _op(c: Any) -> None:
            pipe = c.pipeline()
            pipe.setex(self._k_session(sid), ttl, encoded_stored)
            pipe.sadd(self._k_active(), sid)
            pipe.sadd(self._k_run_sessions(run_id), sid)
            pipe.expire(self._k_run_sessions(run_id), ttl)
            pipe.publish(self._k_events(sid), event_msg)
            pipe.execute()

        self._with_retry(_op)

    def _get_raw_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        raw = self._with_retry(lambda c: c.get(self._k_session(session_id)))
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        raw = self._get_raw_session(session_id)
        return _strip_internal_fields(raw) if raw is not None else None

    def get_session_auth_hash(self, session_id: str) -> Optional[str]:
        raw = self._get_raw_session(session_id)
        if raw is None:
            return None
        val = raw.get("access_token_hash")
        return str(val) if val else None

    def list_sessions(
        self,
        *,
        run_id: Optional[str] = None,
        active_only: bool = False,
    ) -> List[Dict[str, Any]]:
        if run_id:
            sids = list(self._with_retry(lambda c: c.smembers(self._k_run_sessions(run_id))) or [])
        else:
            sids = list(self._with_retry(lambda c: c.smembers(self._k_active())) or [])
        if not sids:
            return []

        raw_values = self._with_retry(lambda c: c.mget([self._k_session(s) for s in sids])) or []
        out: List[Dict[str, Any]] = []
        expired_sids: List[str] = []
        for sid, raw in zip(sids, raw_values):
            if not raw:
                expired_sids.append(sid)
                continue
            try:
                parsed = _strip_internal_fields(json.loads(raw))
            except Exception:
                continue
            if run_id is not None and parsed.get("run_id") != run_id:
                continue
            if active_only and parsed.get("status") not in _ACTIVE_STATUSES:
                continue
            out.append(parsed)
        if expired_sids:
            try:
                self._with_retry(lambda c: c.srem(self._k_active(), *expired_sids))
            except Exception:
                pass
        return sorted(out, key=lambda s: float(s.get("started_at") or 0.0), reverse=True)

    def publish_frame(
        self,
        session_id: str,
        image_bytes: bytes,
        *,
        frame_seq: int,
        content_type: str = "image/png",
        ttl_seconds: Optional[int] = None,
    ) -> None:
        ttl = min(max(30, int(ttl_seconds or self.ttl_seconds)), 180)
        b64 = base64.b64encode(image_bytes).decode("ascii")
        frame_payload = json.dumps(
            {
                "frame_seq": int(frame_seq),
                "content_type": content_type,
                "image_b64": b64,
            },
            ensure_ascii=True,
        )
        event_msg = json.dumps(
            {
                "event": "frame",
                "session_id": session_id,
                "frame_seq": int(frame_seq),
                "content_type": content_type,
                "image_b64": b64,
            },
            ensure_ascii=True,
        )

        def _op(c: Any) -> None:
            pipe = c.pipeline()
            pipe.setex(self._k_frame(session_id), ttl, frame_payload)
            pipe.publish(self._k_events(session_id), event_msg)
            pipe.execute()

        self._with_retry(_op)

    def get_frame(self, session_id: str) -> Tuple[int, str, bytes]:
        raw = self._with_retry(lambda c: c.get(self._k_frame(session_id)))
        if not raw:
            return 0, "image/png", b""
        try:
            data = json.loads(raw)
            seq = int(data.get("frame_seq") or 0)
            ct = str(data.get("content_type") or "image/png")
            img = base64.b64decode(data.get("image_b64") or "")
            return seq, ct, img
        except Exception:
            return 0, "image/png", b""

    def enqueue_command(
        self,
        session_id: str,
        cmd: Dict[str, Any],
        *,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        sess = self.get_session(session_id)
        if sess is not None and sess.get("status") not in _ACTIVE_STATUSES:
            return False

        ttl = max(60, int(ttl_seconds or self.ttl_seconds))
        cmd_copy = dict(cmd)
        cmd_id = str(cmd_copy.get("cmd_id") or uuid.uuid4().hex)
        cmd_copy["cmd_id"] = cmd_id
        serialized = json.dumps(cmd_copy, ensure_ascii=True)

        def _op(c: Any) -> bool:
            added = int(c.sadd(self._k_queued_cmds(session_id), cmd_id) or 0)
            if added == 0:
                return False
            pipe = c.pipeline()
            pipe.expire(self._k_queued_cmds(session_id), ttl)
            pipe.rpush(self._k_cmds(session_id), serialized)
            pipe.expire(self._k_cmds(session_id), ttl)
            pipe.execute()
            return True

        return bool(self._with_retry(_op))

    def pop_commands(self, session_id: str, max_items: int = 25) -> List[Dict[str, Any]]:
        def _op(c: Any) -> List[str]:
            items: List[str] = []
            for _ in range(max_items):
                val = c.lpop(self._k_cmds(session_id))
                if val is None:
                    break
                items.append(val)
            return items

        raw_list = self._with_retry(_op) or []
        out: List[Dict[str, Any]] = []
        for raw in raw_list:
            try:
                cmd = json.loads(raw)
                if not isinstance(cmd, dict):
                    continue
                cid = str(cmd.get("cmd_id") or "")
                if cid:
                    first_seen = int(
                        self._with_retry(lambda c: c.sadd(self._k_seen_cmds(session_id), cid)) or 0
                    )
                    if first_seen == 0:
                        continue
                    self._with_retry(
                        lambda c: c.expire(self._k_seen_cmds(session_id), self.ttl_seconds)
                    )
                out.append(cmd)
            except Exception:
                continue
        return out

    def cancel_run(self, run_id: str, *, ttl_seconds: Optional[int] = None) -> None:
        ttl = max(60, int(ttl_seconds or self.ttl_seconds))

        def _op(c: Any) -> List[str]:
            c.setex(self._k_cancel(run_id), ttl, "1")
            return list(c.smembers(self._k_run_sessions(run_id)) or [])

        sids = self._with_retry(_op) or []
        cancel_msg = json.dumps({"event": "cancel", "run_id": run_id}, ensure_ascii=True)
        for sid in sids:
            try:
                self._with_retry(lambda c: c.publish(self._k_events(sid), cancel_msg))
            except Exception:
                pass

    def is_run_cancelled(self, run_id: str) -> bool:
        try:
            return bool(self._with_retry(lambda c: c.exists(self._k_cancel(run_id))))
        except Exception:
            return False

    def subscribe_events(
        self,
        session_id: str,
        *,
        stop_event: Optional[threading.Event] = None,
        timeout_seconds: float = 0.5,
    ) -> Iterator[Dict[str, Any]]:
        backoff = 0.25
        last_seq = 0
        while stop_event is None or not stop_event.is_set():
            pubsub = None
            sub_client = None
            try:
                sub_client = redis.Redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=2.0,
                    socket_timeout=max(1.5, timeout_seconds + 1.0),
                    retry_on_timeout=True,
                )
                pubsub = sub_client.pubsub(ignore_subscribe_messages=True)
                pubsub.subscribe(self._k_events(session_id))
                backoff = 0.25

                # Emit current snapshot on connect/reconnect so reconnected clients never miss a transition
                snap = self.get_session(session_id)
                if snap is not None:
                    yield {"event": "state", "session": snap}
                seq, ct, img = self.get_frame(session_id)
                if img and seq > last_seq:
                    last_seq = seq
                    yield {
                        "event": "frame",
                        "session_id": session_id,
                        "frame_seq": seq,
                        "content_type": ct,
                        "image_b64": base64.b64encode(img).decode("ascii"),
                    }

                while stop_event is None or not stop_event.is_set():
                    msg = pubsub.get_message(timeout=timeout_seconds)
                    if msg is None:
                        yield {"event": "heartbeat"}
                        continue
                    raw_data = msg.get("data")
                    if not isinstance(raw_data, str):
                        continue
                    try:
                        parsed = json.loads(raw_data)
                        if parsed.get("event") == "frame":
                            last_seq = max(last_seq, int(parsed.get("frame_seq") or 0))
                        yield parsed
                    except Exception:
                        continue
            except (RedisError, OSError) as exc:
                logger.warning(
                    "Redis Pub/Sub disconnected; attempting reconnect",
                    extra={"extra_data": {"session_id": session_id, "error": type(exc).__name__}},
                )
                time.sleep(backoff)
                backoff = min(2.0, backoff * 2)
            finally:
                if pubsub is not None:
                    try:
                        pubsub.close()
                    except Exception:
                        pass
                if sub_client is not None:
                    try:
                        sub_client.close()
                    except Exception:
                        pass

    def cleanup_session(self, session_id: str) -> None:
        try:
            self._with_retry(
                lambda c: c.delete(
                    self._k_frame(session_id),
                    self._k_cmds(session_id),
                    self._k_queued_cmds(session_id),
                    self._k_seen_cmds(session_id),
                )
            )
        except Exception:
            pass

    def cleanup_run(self, run_id: str) -> None:
        try:
            sids = list(self._with_retry(lambda c: c.smembers(self._k_run_sessions(run_id))) or [])
            for sid in sids:
                self.cleanup_session(sid)
            self._with_retry(lambda c: c.delete(self._k_cancel(run_id), self._k_run_sessions(run_id)))
        except Exception:
            pass

    def reset(self) -> None:
        try:
            sids = list(self._with_retry(lambda c: c.smembers(self._k_active())) or [])
            for sid in sids:
                self.cleanup_session(sid)
                self._with_retry(lambda c: c.delete(self._k_session(sid)))
            self._with_retry(lambda c: c.delete(self._k_active()))
        except Exception:
            pass


_transport_lock = threading.Lock()
_transport_instance: Optional[HitlTransport] = None
_transport_redis_url: Optional[str] = None


def get_hitl_transport() -> HitlTransport:
    """Return process-local transport wired to Redis when REDIS_URL is set, else RAM."""
    global _transport_instance, _transport_redis_url
    settings = get_settings()
    target_url = (settings.redis_url or "").strip()
    with _transport_lock:
        if _transport_instance is None or _transport_redis_url != target_url:
            if target_url:
                _transport_instance = RedisHitlTransport(
                    target_url,
                    ttl_seconds=settings.hitl_token_ttl_seconds,
                )
            else:
                _transport_instance = InMemoryHitlTransport()
            _transport_redis_url = target_url
        return _transport_instance


def reset_hitl_transport() -> None:
    """Clear transport singleton state (useful across test runs)."""
    global _transport_instance, _transport_redis_url
    with _transport_lock:
        if _transport_instance is not None:
            _transport_instance.reset()
        _transport_instance = None
        _transport_redis_url = None
