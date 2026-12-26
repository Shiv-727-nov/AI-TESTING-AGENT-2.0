"""Structured JSON logging, correlation context, secret redaction, and metrics."""

import contextlib
import contextvars
import json
import logging
import re
import threading
import time
from collections import Counter
from typing import Any, Dict, Iterator, Optional

request_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("request_id", default=None)
run_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("run_id", default=None)
test_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("test_id", default=None)
component_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("component", default=None)

_SENSITIVE_HEADER_KEYS = {
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "x-auth-token",
    "x-csrf-token",
    "x-hitl-token",
}
_SENSITIVE_FIELD_RE = re.compile(
    r"(?:password|passwd|passcode|secret|token|hitl_token|hitl_access_token|api_key|apikey|access_token|refresh_token|client_secret|session_id|private_key|otp|mfa_code|totp|verification_code)",
    re.I,
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", re.I)
_KV_SECRET_RE = re.compile(
    r'(["\']?(?:password|passwd|passcode|secret|token|hitl_token|hitl_access_token|api_key|apikey|authorization|otp|verification_code)["\']?\s*[:=]\s*["\']?)([^"\'\s,&}{]+)',
    re.I,
)


def redact_sensitive_text(text: Any) -> str:
    """Scrub bearer tokens and inline credential pairs from strings."""
    if text is None:
        return ""
    s = str(text)
    s = _BEARER_RE.sub(r"\1[REDACTED]", s)
    s = _KV_SECRET_RE.sub(r"\1[REDACTED]", s)
    return s


def redact_sensitive_dict(data: Any, max_depth: int = 5) -> Any:
    """Recursively redact sensitive keys/headers inside dicts and lists."""
    if max_depth <= 0:
        return data
    if isinstance(data, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in data.items():
            key_str = str(k)
            low = key_str.lower()
            if low in _SENSITIVE_HEADER_KEYS or _SENSITIVE_FIELD_RE.search(key_str):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = redact_sensitive_dict(v, max_depth=max_depth - 1)
        return cleaned
    if isinstance(data, list):
        return [redact_sensitive_dict(item, max_depth=max_depth - 1) for item in data]
    if isinstance(data, str):
        return redact_sensitive_text(data)
    return data


@contextlib.contextmanager
def correlation_context(
    *,
    request_id: Optional[str] = None,
    run_id: Optional[str] = None,
    test_id: Optional[str] = None,
    component: Optional[str] = None,
) -> Iterator[None]:
    """Bind correlation identifiers onto current contextvars cleanly."""
    tokens = []
    if request_id is not None:
        tokens.append((request_id_var, request_id_var.set(request_id)))
    if run_id is not None:
        tokens.append((run_id_var, run_id_var.set(run_id)))
    if test_id is not None:
        tokens.append((test_id_var, test_id_var.set(test_id)))
    if component is not None:
        tokens.append((component_var, component_var.set(component)))
    try:
        yield
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON log formatter enriched with correlation IDs and redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage()),
        }
        req_id = getattr(record, "request_id", None) or request_id_var.get()
        run_id = getattr(record, "run_id", None) or run_id_var.get()
        test_id = getattr(record, "test_id", None) or test_id_var.get()
        comp = getattr(record, "component", None) or component_var.get()
        if req_id:
            payload["request_id"] = req_id
        if run_id:
            payload["run_id"] = run_id
        if test_id:
            payload["test_id"] = test_id
        if comp:
            payload["component"] = comp
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload["data"] = redact_sensitive_dict(extra_data)
        if record.exc_info:
            payload["exception"] = redact_sensitive_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level_name: str = "INFO") -> None:
    """Configure root logger for structured JSON output cleanly once."""
    root = logging.getLogger("perigee")
    level = getattr(logging, (level_name or "INFO").upper(), logging.INFO)
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        root.addHandler(handler)
    else:
        for h in root.handlers:
            h.setFormatter(JsonLogFormatter())
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(f"perigee.{name}")


class MetricsRegistry:
    """Thread-safe in-process operational counters and engine timings."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Counter[str] = Counter()
        self._timings: Dict[str, Dict[str, float]] = {}

    def inc(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def observe_duration(self, name: str, duration_seconds: float) -> None:
        with self._lock:
            entry = self._timings.setdefault(name, {"count": 0.0, "sum_s": 0.0, "max_s": 0.0})
            entry["count"] += 1.0
            entry["sum_s"] += float(duration_seconds)
            if duration_seconds > entry["max_s"]:
                entry["max_s"] = float(duration_seconds)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            timings_out: Dict[str, Dict[str, float]] = {}
            for k, v in self._timings.items():
                avg = round(v["sum_s"] / v["count"], 4) if v["count"] > 0 else 0.0
                timings_out[k] = {
                    "count": int(v["count"]),
                    "avg_seconds": avg,
                    "max_seconds": round(v["max_s"], 4),
                }
            return {
                "counters": dict(self._counters),
                "timings": timings_out,
            }

    def to_prometheus_text(self) -> str:
        snap = self.snapshot()
        lines = []
        for k, v in sorted(snap["counters"].items()):
            safe_k = re.sub(r"[^a-zA-Z0-9_]", "_", k)
            lines.append(f"# TYPE perigee_{safe_k} counter")
            lines.append(f"perigee_{safe_k} {v}")
        for k, v in sorted(snap["timings"].items()):
            safe_k = re.sub(r"[^a-zA-Z0-9_]", "_", k)
            lines.append(f"# TYPE perigee_{safe_k}_avg_seconds gauge")
            lines.append(f"perigee_{safe_k}_avg_seconds {v['avg_seconds']}")
        return "\n".join(lines) + ("\n" if lines else "")


metrics = MetricsRegistry()
