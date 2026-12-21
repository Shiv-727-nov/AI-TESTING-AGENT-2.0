"""Distributed Multi-Process HITL, Redis Pub/Sub, Capability Security & Reliability Tests.

Uses a lightweight in-test RESP2 TCP server so ``redis.Redis`` exercises real
TCP socket serialization, pipelining, and Redis Pub/Sub across separate OS
processes (API process + ``python -m orchestration.worker`` subprocess) with
ZERO shared Python memory.
"""

from __future__ import annotations

import http.server
import json
import os
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from http.cookies import SimpleCookie
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qs

import pytest
from fastapi.testclient import TestClient

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from core.settings import reset_settings_cache
from db import repository
from db.session import init_db, reset_db_engine
from hitl.manager import get_hitl_manager
from hitl.transport import RedisHitlTransport, get_hitl_transport, reset_hitl_transport
from main import app
from utils.playwright_runner import execute_playwright_test


class _RespState:
    """Thread-safe in-memory Redis store + Pub/Sub router for RESP2 TCP server."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.kv: Dict[str, Tuple[str, Optional[float]]] = {}
        self.sets: Dict[str, Set[str]] = {}
        self.lists: Dict[str, List[str]] = {}
        self.subscribers: Dict[str, List[Tuple[socket.socket, threading.Lock]]] = {}
        self.all_sockets: List[socket.socket] = []

    def _prune_if_expired(self, key: str) -> None:
        item = self.kv.get(key)
        if item is not None and item[1] is not None and time.time() > item[1]:
            self.kv.pop(key, None)

    def encode_resp(self, val: Any) -> bytes:
        if val is None:
            return b"$-1\r\n"
        if isinstance(val, int):
            return f":{val}\r\n".encode("ascii")
        if isinstance(val, tuple) and len(val) == 2 and val[0] == "__simple__":
            return f"+{val[1]}\r\n".encode("utf-8")
        if isinstance(val, (list, tuple)):
            parts = [f"*{len(val)}\r\n".encode("ascii")]
            for item in val:
                parts.append(self.encode_resp(item))
            return b"".join(parts)
        raw = str(val).encode("utf-8")
        return f"${len(raw)}\r\n".encode("ascii") + raw + b"\r\n"

    def read_resp_command(self, rfile: Any) -> Optional[List[str]]:
        line = rfile.readline()
        if not line:
            return None
        line_s = line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line_s:
            return []
        if line_s.startswith("*"):
            count = int(line_s[1:])
            args: List[str] = []
            for _ in range(count):
                hdr = rfile.readline().decode("utf-8", errors="replace").rstrip("\r\n")
                if not hdr.startswith("$"):
                    raise ValueError(f"Unexpected bulk header: {hdr!r}")
                n = int(hdr[1:])
                if n == -1:
                    args.append("")
                else:
                    data = rfile.read(n)
                    rfile.read(2)  # \r\n
                    args.append(data.decode("utf-8", errors="replace"))
            return args
        return line_s.split()

    def execute_command(
        self,
        args: List[str],
        sock: socket.socket,
        send_lock: threading.Lock,
        subscribed_channels: Set[str],
    ) -> Any:
        cmd = args[0].upper() if args else ""
        if cmd == "PING":
            return ("__simple__", args[1] if len(args) > 1 else "PONG")
        if cmd == "QUIT":
            return ("__simple__", "OK")
        if cmd in ("CLIENT", "SELECT"):
            return ("__simple__", "OK")
        if cmd == "HELLO":
            return ["server", "mini-resp", "proto", 2]

        with self.lock:
            if cmd == "SET":
                exp = None
                if len(args) >= 5 and args[3].upper() == "EX":
                    exp = time.time() + float(args[4])
                self.kv[args[1]] = (args[2], exp)
                return ("__simple__", "OK")
            if cmd == "SETEX":
                ttl = float(args[2])
                self.kv[args[1]] = (args[3], time.time() + ttl)
                return ("__simple__", "OK")
            if cmd == "GET":
                self._prune_if_expired(args[1])
                item = self.kv.get(args[1])
                return item[0] if item is not None else None
            if cmd == "MGET":
                out = []
                for k in args[1:]:
                    self._prune_if_expired(k)
                    item = self.kv.get(k)
                    out.append(item[0] if item is not None else None)
                return out
            if cmd == "EXPIRE":
                k, ttl = args[1], float(args[2])
                if k in self.kv:
                    self.kv[k] = (self.kv[k][0], time.time() + ttl)
                    return 1
                return 1 if (k in self.sets or k in self.lists) else 0
            if cmd == "EXISTS":
                cnt = 0
                for k in args[1:]:
                    self._prune_if_expired(k)
                    if k in self.kv or k in self.sets or k in self.lists:
                        cnt += 1
                return cnt
            if cmd == "DEL":
                deleted = 0
                for k in args[1:]:
                    if k in self.kv or k in self.sets or k in self.lists:
                        deleted += 1
                    self.kv.pop(k, None)
                    self.sets.pop(k, None)
                    self.lists.pop(k, None)
                return deleted
            if cmd == "SADD":
                s = self.sets.setdefault(args[1], set())
                added = 0
                for m in args[2:]:
                    if m not in s:
                        s.add(m)
                        added += 1
                return added
            if cmd == "SMEMBERS":
                return list(self.sets.get(args[1], set()))
            if cmd == "SREM":
                s = self.sets.get(args[1], set())
                removed = 0
                for m in args[2:]:
                    if m in s:
                        s.remove(m)
                        removed += 1
                return removed
            if cmd == "RPUSH":
                lst = self.lists.setdefault(args[1], [])
                lst.extend(args[2:])
                return len(lst)
            if cmd == "LPOP":
                lst = self.lists.get(args[1])
                if not lst:
                    return None
                return lst.pop(0)
            if cmd == "PUBLISH":
                channel, message = args[1], args[2]
                subs = list(self.subscribers.get(channel, []))
                delivered = 0
                for sub_sock, sub_lock in subs:
                    frame = self.encode_resp(["message", channel, message])
                    try:
                        with sub_lock:
                            sub_sock.sendall(frame)
                        delivered += 1
                    except Exception:
                        pass
                return delivered
            if cmd == "SUBSCRIBE":
                for ch in args[1:]:
                    subscribed_channels.add(ch)
                    lst = self.subscribers.setdefault(ch, [])
                    lst.append((sock, send_lock))
                    ack = self.encode_resp(["subscribe", ch, len(subscribed_channels)])
                    with send_lock:
                        sock.sendall(ack)
                return "__handled__"
            if cmd == "UNSUBSCRIBE":
                targets = args[1:] if len(args) > 1 else list(subscribed_channels)
                for ch in targets:
                    subscribed_channels.discard(ch)
                    self.subscribers[ch] = [pair for pair in self.subscribers.get(ch, []) if pair[0] is not sock]
                    ack = self.encode_resp(["unsubscribe", ch, len(subscribed_channels)])
                    with send_lock:
                        sock.sendall(ack)
                return "__handled__"
        return ("__simple__", "OK")

    def disconnect_all_clients(self) -> None:
        with self.lock:
            socks = list(self.all_sockets)
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                s.close()
            except Exception:
                pass


def _make_resp_handler(state: _RespState):
    class _Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            send_lock = threading.Lock()
            subscribed: Set[str] = set()
            with state.lock:
                state.all_sockets.append(self.request)
            rfile = self.request.makefile("rb")
            multi_active = False
            multi_queue: List[List[str]] = []
            try:
                while True:
                    args = state.read_resp_command(rfile)
                    if args is None:
                        break
                    if not args:
                        continue
                    op = args[0].upper()
                    if op == "MULTI":
                        multi_active = True
                        multi_queue.clear()
                        with send_lock:
                            self.request.sendall(state.encode_resp(("__simple__", "OK")))
                        continue
                    if op == "DISCARD":
                        multi_active = False
                        multi_queue.clear()
                        with send_lock:
                            self.request.sendall(state.encode_resp(("__simple__", "OK")))
                        continue
                    if op == "EXEC":
                        multi_active = False
                        results = []
                        with state.lock:
                            for q_args in multi_queue:
                                results.append(state.execute_command(q_args, self.request, send_lock, subscribed))
                        multi_queue.clear()
                        with send_lock:
                            self.request.sendall(state.encode_resp(results))
                        continue
                    if multi_active:
                        multi_queue.append(args)
                        with send_lock:
                            self.request.sendall(state.encode_resp(("__simple__", "QUEUED")))
                        continue
                    res = state.execute_command(args, self.request, send_lock, subscribed)
                    if res != "__handled__":
                        with send_lock:
                            self.request.sendall(state.encode_resp(res))
                    if op == "QUIT":
                        break
            except Exception:
                pass
            finally:
                with state.lock:
                    for ch in subscribed:
                        state.subscribers[ch] = [p for p in state.subscribers.get(ch, []) if p[0] is not self.request]
                    if self.request in state.all_sockets:
                        state.all_sockets.remove(self.request)
                try:
                    rfile.close()
                except Exception:
                    pass

    return _Handler


@pytest.fixture
def resp_server():
    state = _RespState()

    class _ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _ReusableTCPServer(("127.0.0.1", 0), _make_resp_handler(state))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"redis://127.0.0.1:{port}/0", state
    finally:
        state.disconnect_all_clients()
        srv.shutdown()
        srv.server_close()


class _DistAuthHandler(http.server.BaseHTTPRequestHandler):
    fail_portal_once_after_otp = False
    _otp_cookie = "DIST_OK_COOKIE_999"

    def _cookies(self) -> Dict[str, str]:
        c = SimpleCookie()
        if self.headers.get("Cookie"):
            c.load(self.headers["Cookie"])
        return {k: v.value for k, v in c.items()}

    def _send(self, code: int, html: str, cookies=None) -> None:
        b = html.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        for sc in (cookies or []):
            self.send_header("Set-Cookie", sc)
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        cookies = self._cookies()
        if path == "/login":
            self._send(
                200,
                """<!doctype html><html><head><title>Dist Login</title></head><body><main>
                <form method="POST" action="/login">
                  <input id="username" name="username" />
                  <input id="password" name="password" type="password" />
                  <button id="login-submit" type="submit">Sign In</button>
                </form></main></body></html>""",
            )
            return
        if path == "/verify-otp":
            self._send(
                200,
                """<!doctype html><html><head><title>Verify OTP</title></head><body><main>
                <form method="POST" action="/verify-otp">
                  <input id="otp" name="otp" autocomplete="one-time-code" placeholder="OTP" />
                  <button id="otp-submit" type="submit">Verify Code</button>
                </form>
                <form method="POST" action="/resend-otp">
                  <button id="resend-otp" type="submit">Resend Code</button>
                </form></main></body></html>""",
            )
            return
        if path == "/portal":
            if cookies.get("dist_auth") != self._otp_cookie:
                self.send_response(302)
                self.send_header("Location", "/login")
                self.end_headers()
                return
            if self.__class__.fail_portal_once_after_otp:
                # Immediately close socket cleanly after verification to simulate crashed target during resume
                self.send_response(302)
                self.send_header("Location", "/login")
                self.end_headers()
                return
            self._send(
                200,
                """<!doctype html><html><head><title>Distributed Portal</title></head><body>
                <header><nav><a href="/logout">Logout</a></nav></header>
                <main><h1>Distributed Auth Success</h1><p id="done">Ready</p></main></body></html>""",
            )
            return
        if path == "/landing":
            if cookies.get("dist_auth") != self._otp_cookie:
                self.send_response(302)
                self.send_header("Location", "/login")
                self.end_headers()
                return
            self._send(
                200,
                """<!doctype html><html><head><title>Landing</title></head><body>
                <main><p>Redirected Landing</p></main></body></html>""",
            )
            return
        self._send(200, "<html><body><main>Home</main></body></html>")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length).decode("utf-8") if length > 0 else ""
        form = {k: v[0] for k, v in parse_qs(body).items()}
        path = self.path.split("?", 1)[0]
        if path == "/login":
            if form.get("password") == "DistPass!42":
                self.send_response(302)
                self.send_header("Location", "/verify-otp")
                self.end_headers()
            else:
                self._send(
                    401,
                    """<html><body><main><div role="alert" class="error">Invalid password</div>
                    <form method="POST" action="/login"><input id="username" name="username"/><input id="password" name="password" type="password"/><button id="login-submit">Sign In</button></form>
                    </main></body></html>""",
                )
            return
        if path == "/verify-otp":
            otp = form.get("otp", "").strip()
            if otp == "246810":
                dest = "/landing" if self.__class__.fail_portal_once_after_otp else "/portal"
                self.send_response(302)
                self.send_header("Location", dest)
                self.send_header("Set-Cookie", f"dist_auth={self._otp_cookie}; Path=/; HttpOnly")
                self.end_headers()
            else:
                self._send(
                    401,
                    """<html><body><main><div role="alert" class="error">Invalid OTP</div>
                    <form method="POST" action="/verify-otp"><input id="otp" name="otp" autocomplete="one-time-code"/><button id="otp-submit">Verify Code</button></form>
                    <form method="POST" action="/resend-otp"><button id="resend-otp" type="submit">Resend Code</button></form>
                    </main></body></html>""",
                )
            return
        if path == "/resend-otp":
            self._send(200, "<html><body><main><p>Resent</p><form method='POST' action='/verify-otp'><input id='otp' name='otp' autocomplete='one-time-code'/><button id='otp-submit'>Verify Code</button></form></main></body></html>")
            return

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def dist_target_url():
    _DistAuthHandler.fail_portal_once_after_otp = False
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DistAuthHandler) as httpd:
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        yield f"http://127.0.0.1:{port}"
        httpd.shutdown()


def test_cross_process_api_and_worker_via_redis(resp_server, dist_target_url: str, monkeypatch):
    """Prove separate API process and separate Worker OS process communicate strictly via Redis."""
    redis_url, _ = resp_server

    with tempfile.TemporaryDirectory(prefix="perigee_dist_test_") as tmp_dir:
        db_path = os.path.join(tmp_dir, "dist.db").replace("\\", "/")
        ev_dir = os.path.join(tmp_dir, "evidence")
        db_url = f"sqlite:///{db_path}"

        monkeypatch.setenv("DATABASE_URL", db_url)
        monkeypatch.setenv("EVIDENCE_DIR", ev_dir)
        monkeypatch.setenv("REDIS_URL", redis_url)
        monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
        monkeypatch.setenv("START_EMBEDDED_WORKER", "false")
        monkeypatch.setenv("HITL_ENABLED", "true")
        monkeypatch.setenv("HITL_TIMEOUT_SECONDS", "45")
        reset_settings_cache()
        reset_db_engine()
        reset_hitl_transport()
        init_db()

        worker_env = os.environ.copy()
        worker_env.update({
            "DATABASE_URL": db_url,
            "EVIDENCE_DIR": ev_dir,
            "REDIS_URL": redis_url,
            "ALLOW_LOCALHOST_TARGETS": "true",
            "WORKER_CONCURRENCY": "1",
            "HITL_ENABLED": "true",
            "HITL_TIMEOUT_SECONDS": "45",
            "PYTHONUNBUFFERED": "1",
        })
        worker_proc = subprocess.Popen(
            [sys.executable, "-m", "orchestration.worker"],
            cwd=backend_dir,
            env=worker_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            with TestClient(app) as client:
                assert get_hitl_transport().backend_name == "redis"

                resp = client.post(
                    "/runs",
                    json={
                        "app_url": dist_target_url,
                        "discovery_enabled": False,
                        "api_enabled": False,
                        "load_enabled": False,
                        "security_enabled": False,
                        "browsers": ["chromium"],
                        "hitl_enabled": True,
                        "hitl_timeout_seconds": 45,
                        "tests": [
                            {
                                "test_id": "DIST-01",
                                "title": "Cross-process HITL verification",
                                "url": f"{dist_target_url}/portal",
                                "steps": [{"action": "wait_for", "selector": "#done"}],
                                "expected": [{"type": "text_contains", "value": "Distributed Auth Success"}],
                            }
                        ],
                    },
                )
                assert resp.status_code == 202, resp.text
                run_id = resp.json()["run_id"]
                token = resp.json()["hitl_access_token"]
                headers = {"X-HITL-Token": token}

                # API process MUST have empty local HitlManager session registry (proves zero shared memory)
                sid = None
                for _ in range(80):
                    r_hitl = client.get(f"/runs/{run_id}/hitl", headers=headers)
                    assert r_hitl.status_code == 200
                    items = r_hitl.json()["sessions"]
                    if items and items[0]["status"] == "awaiting_human":
                        sid = items[0]["session_id"]
                        break
                    time.sleep(0.25)

                assert sid is not None, "Separate worker subprocess did not publish HITL session to Redis"
                assert get_hitl_manager().get_session(sid) is None

                # Frame arrives cleanly over Redis in API process
                got_frame = False
                for _ in range(25):
                    fr = client.get(f"/hitl/{sid}/frame", headers=headers)
                    if fr.status_code == 200 and fr.content.startswith(b"\x89PNG"):
                        got_frame = True
                        break
                    time.sleep(0.2)
                assert got_frame

                # Duplicate cmd_id deduplication test across Redis
                dup_cmd = {
                    "cmd_id": "cmd-dedupe-1",
                    "kind": "fill_selector",
                    "selector": "#username",
                    "text": "dist@perigee.test",
                }
                first_in = client.post(f"/hitl/{sid}/input", headers=headers, json=dup_cmd)
                second_in = client.post(f"/hitl/{sid}/input", headers=headers, json=dup_cmd)
                assert first_in.json()["accepted"] is True
                assert second_in.json()["accepted"] is False

                # Connect over API WebSocket -> Redis Pub/Sub -> Worker Playwright -> Password + OTP
                with client.websocket_connect(f"/hitl/{sid}/stream", headers=headers) as ws:
                    init_ev = json.loads(ws.receive_text())
                    assert init_ev["session"]["session_id"] == sid
                    ws.send_text(json.dumps({"cmd_id": "pw-1", "kind": "fill_selector", "selector": "#password", "text": "DistPass!42"}))
                    ws.send_text(json.dumps({"cmd_id": "sub-1", "kind": "click_selector", "selector": "#login-submit"}))

                otp_paused = False
                for _ in range(30):
                    st = client.get(f"/hitl/{sid}", headers=headers).json()
                    if st["challenge_kind"] == "otp_mfa" and st["status"] == "awaiting_human":
                        otp_paused = True
                        break
                    time.sleep(0.2)
                assert otp_paused

                client.post(f"/hitl/{sid}/input", headers=headers, json={"kind": "fill_selector", "selector": "#otp", "text": "246810"})
                client.post(f"/hitl/{sid}/input", headers=headers, json={"kind": "click_selector", "selector": "#otp-submit"})

                done_run = None
                for _ in range(60):
                    rr = client.get(f"/runs/{run_id}").json()
                    if rr["status"] in ("completed", "partial", "failed", "cancelled"):
                        done_run = rr
                        break
                    time.sleep(0.25)

                assert done_run is not None
                assert done_run["status"] == "completed", done_run
                final_sess = client.get(f"/hitl/{sid}", headers=headers).json()
                assert final_sess["verification_succeeded"] is True
                assert final_sess["resumed"] is True
                assert final_sess["status"] == "resumed"
        finally:
            worker_proc.terminate()
            try:
                worker_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                worker_proc.kill()
            reset_hitl_transport()
            reset_db_engine()
            reset_settings_cache()


def test_redis_transport_reconnects_after_drop(resp_server):
    """Verify RedisHitlTransport recovers gracefully when Redis sockets drop and reconnect."""
    redis_url, state = resp_server
    transport = RedisHitlTransport(redis_url, ttl_seconds=120)
    assert transport.ping() is True

    transport.publish_session(
        {
            "session_id": "hitl_reconn_01",
            "run_id": "run_reconn_01",
            "test_id": "T1",
            "browser": "chromium",
            "page_url": "http://127.0.0.1/login",
            "intended_url": "http://127.0.0.1/portal",
            "challenge_kind": "otp_mfa",
            "status": "awaiting_human",
            "started_at": time.time(),
        },
        access_token_hash="abc123",
    )

    # Simulate abrupt Redis TCP connection drop
    state.disconnect_all_clients()

    # Subsequent operations must auto-reconnect and continue cleanly + dedupe cmd_id
    transport.publish_frame("hitl_reconn_01", b"\x89PNG\r\n\x1a\nFRAME", frame_seq=2)
    assert transport.enqueue_command("hitl_reconn_01", {"cmd_id": "dedup-x", "kind": "press", "key": "Enter"}) is True
    assert transport.enqueue_command("hitl_reconn_01", {"cmd_id": "dedup-x", "kind": "press", "key": "Enter"}) is False
    popped = transport.pop_commands("hitl_reconn_01")
    assert len(popped) == 1 and popped[0]["cmd_id"] == "dedup-x"
    seq, _, img = transport.get_frame("hitl_reconn_01")
    assert seq == 2 and img.endswith(b"FRAME")


def test_post_hitl_continuation_failure_never_reports_resumed(dist_target_url: str, monkeypatch):
    """If post-HITL intended URL bounces back to auth / fails to continue, session MUST NOT be marked resumed=True."""
    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
    monkeypatch.setenv("HITL_ENABLED", "true")
    reset_settings_cache()
    _DistAuthHandler.fail_portal_once_after_otp = True

    def _drive_otp():
        from hitl.manager import HitlCommand

        sent_pw = False
        sent_otp = False
        for _ in range(100):
            sessions = get_hitl_manager().list_sessions(run_id="run_resume_fail_check", active_only=True)
            if sessions:
                s = sessions[0]
                if s.challenge_kind == "password_login" and not sent_pw:
                    sent_pw = True
                    s.push_command(HitlCommand(kind="fill_selector", selector="#password", text="DistPass!42"))
                    s.push_command(HitlCommand(kind="click_selector", selector="#login-submit"))
                elif s.challenge_kind == "otp_mfa" and not sent_otp:
                    sent_otp = True
                    s.push_command(HitlCommand(kind="fill_selector", selector="#otp", text="246810"))
                    s.push_command(HitlCommand(kind="click_selector", selector="#otp-submit"))
                    break
            time.sleep(0.15)

    t = threading.Thread(target=_drive_otp, daemon=True)
    t.start()

    res = execute_playwright_test(
        {
            "test_id": "HITL-RESUME-FAIL",
            "title": "Post-HITL bounce back to auth fails continuation check",
            "url": f"{dist_target_url}/portal",
            "steps": [{"action": "wait_for", "selector": "#done", "timeout_ms": 2500}],
            "expected": [{"type": "text_contains", "value": "Distributed Auth Success"}],
        },
        hitl_enabled=True,
        hitl_timeout_seconds=15,
        run_id="run_resume_fail_check",
    )
    t.join(timeout=5)
    assert res["status"] == "failed"
    assert res["hitl_events"], res
    ev = res["hitl_events"][0]
    assert ev["verification_succeeded"] is True, (res.get("error"), ev)
    assert ev["resumed"] is False
    assert ev["status"] == "resume_failed"


@pytest.mark.parametrize("browser_name", ["chromium", "firefox", "webkit"])
def test_hitl_browser_engine_matrix(browser_name: str, dist_target_url: str, monkeypatch):
    """Execute full HITL flow on each Playwright browser binary present on host (honest skip if absent)."""
    from playwright.sync_api import sync_playwright
    from hitl.manager import HitlCommand

    with sync_playwright() as p:
        exe = getattr(p, browser_name).executable_path
        if not exe or not os.path.exists(exe):
            pytest.skip(f"Playwright {browser_name} binary is not installed on host ({exe!r})")

    monkeypatch.setenv("ALLOW_LOCALHOST_TARGETS", "true")
    monkeypatch.setenv("HITL_ENABLED", "true")
    reset_settings_cache()
    run_id = f"run_browser_{browser_name}"

    stop_drv = threading.Event()

    def _drive_browser():
        sent_pw = False
        sent_bad_otp = False
        sent_good_otp = False
        deadline = time.time() + 45.0
        while not stop_drv.is_set() and time.time() < deadline:
            sessions = get_hitl_manager().list_sessions(run_id=run_id, active_only=True)
            if sessions:
                s = sessions[0]
                if s.challenge_kind == "password_login" and not sent_pw:
                    sent_pw = True
                    s.push_command(HitlCommand(kind="fill_selector", selector="#username", text="u"))
                    s.push_command(HitlCommand(kind="fill_selector", selector="#password", text="DistPass!42"))
                    s.push_command(HitlCommand(kind="click_selector", selector="#login-submit"))
                elif s.challenge_kind == "otp_mfa" and not sent_bad_otp:
                    sent_bad_otp = True
                    s.push_command(HitlCommand(kind="fill_selector", selector="#otp", text="000000"))
                    s.push_command(HitlCommand(kind="click_selector", selector="#otp-submit"))
                elif s.challenge_kind == "otp_mfa" and sent_bad_otp and not sent_good_otp and "invalid" in (s.last_error_notice or "").lower():
                    sent_good_otp = True
                    s.push_command(HitlCommand(kind="click_selector", selector="#resend-otp"))
                    time.sleep(0.5)
                    s.push_command(HitlCommand(kind="fill_selector", selector="#otp", text="246810"))
                    s.push_command(HitlCommand(kind="click_selector", selector="#otp-submit"))
                    break
            time.sleep(0.15)

    t = threading.Thread(target=_drive_browser, daemon=True)
    t.start()
    try:
        res = execute_playwright_test(
            {
                "test_id": f"BROWSER-{browser_name.upper()}",
                "title": f"HITL matrix on {browser_name}",
                "url": f"{dist_target_url}/portal",
                "steps": [{"action": "wait_for", "selector": "#done"}],
                "expected": [{"type": "text_contains", "value": "Distributed Auth Success"}],
            },
            browser_type=browser_name,
            hitl_enabled=True,
            hitl_timeout_seconds=30,
            run_id=run_id,
        )
    finally:
        stop_drv.set()
        t.join(timeout=5)
    assert res["status"] == "passed", (res.get("error"), res.get("hitl_events"), res.get("steps"))
    assert res["hitl_events"] and res["hitl_events"][0]["resumed"] is True
