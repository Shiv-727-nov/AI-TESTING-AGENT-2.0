"""Bearer-token authentication for the execution service (review item R-01).

Every HTTP route requires ``Authorization: Bearer <token>`` when
``AUTH_REQUIRED`` is on, except the health probes and the human-in-the-loop
routes. The HITL routes keep their own per-run capability token
(``X-HITL-Token``): the person solving a CAPTCHA holds that token, not an API
token.

Only SHA-256 hex digests of accepted tokens are configured (``API_TOKENS``), and
a presented token is hashed and compared with ``hmac.compare_digest``.

Implemented as ASGI middleware rather than a route dependency so that the
``/evidence`` static mount is covered as well.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from typing import Any, Awaitable, Callable, Dict, Iterable, Optional

from core.logging_config import get_logger
from core.settings import Settings, get_settings

logger = get_logger("auth")

_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

#: Paths that never need an API token.
PUBLIC_PATHS = frozenset({"/health", "/health/live", "/health/ready"})
#: Paths that authenticate with the HITL capability token instead.
_HITL_PATH_RE = re.compile(r"^/hitl(/.*)?$|^/runs/[^/]+/hitl/?$")


class AuthConfigurationError(RuntimeError):
    """Raised at startup when authentication is required but cannot work."""


def validate_auth_settings(settings: Optional[Settings] = None) -> None:
    """Refuse to start with an auth configuration that would fail open or lock everyone out."""
    s = settings or get_settings()
    bad = [d for d in s.api_token_digests if not _HEX_DIGEST_RE.fullmatch(d)]
    if bad:
        raise AuthConfigurationError(
            "API_TOKENS must hold SHA-256 hex digests (64 hex characters), not tokens. "
            "Compute one with: python -c \"import hashlib;print(hashlib.sha256(b'TOKEN').hexdigest())\""
        )
    if s.auth_required and s.is_prod and not s.api_token_digests:
        raise AuthConfigurationError(
            "AUTH_REQUIRED is on in production but API_TOKENS is empty: no client could call "
            "this service. Set API_TOKENS to the SHA-256 digest of each accepted bearer token."
        )


def is_exempt_path(path: str, method: str = "GET") -> bool:
    if method.upper() == "OPTIONS":
        return True  # CORS preflight carries no credentials
    if path in PUBLIC_PATHS:
        return True
    return bool(_HITL_PATH_RE.match(path))


def _bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    raw = authorization.strip()
    if raw[:7].lower() != "bearer ":
        return None
    token = raw[7:].strip()
    return token or None


def token_is_valid(token: Optional[str], digests: Iterable[str]) -> bool:
    if not token:
        return False
    presented = hashlib.sha256(token.encode("utf-8")).hexdigest()
    ok = False
    for expected in digests:
        # No early exit: every configured digest is compared.
        if hmac.compare_digest(presented, expected):
            ok = True
    return ok


def _header(scope: Dict[str, Any], name: bytes) -> Optional[str]:
    for key, value in scope.get("headers") or []:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class BearerAuthMiddleware:
    """Reject unauthenticated HTTP requests with a JSON 401."""

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        settings = get_settings()
        path = scope.get("path") or "/"
        if not settings.auth_required or is_exempt_path(path, scope.get("method") or "GET"):
            await self.app(scope, receive, send)
            return
        token = _bearer_token(_header(scope, b"authorization"))
        if token_is_valid(token, settings.api_token_digests):
            await self.app(scope, receive, send)
            return

        body = json.dumps({"detail": "Missing or invalid bearer token."}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"www-authenticate", b'Bearer realm="perigee-execution"'),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
