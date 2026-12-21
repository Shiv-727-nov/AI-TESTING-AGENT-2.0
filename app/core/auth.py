"""Who is calling: bearer-token authentication for every API route (review item R-01).

Before this module anyone who could reach the API could start paid LLM calls,
launch browsers, rewrite execution settings and record approvals under any
name they typed.

* **Tokens.** `AUTH_TOKENS` maps an actor name to the SHA-256 hex digest of
  that person's token, e.g. ``{"human:priya": "9f86d0..."}``. Only digests are
  configured, so the settings never hold a usable secret. A request presents
  ``Authorization: Bearer <token>``; the digest is compared in constant time.
* **When it is required.** `AUTH_REQUIRED` defaults to on everywhere except
  `APP_ENV=development`. The app refuses to start with auth required and no
  tokens configured, rather than starting open.
* **Every route but `/health` and `/api/v1/me`.** Enforced as a dependency on
  the v1 router and the demo router, so a new route is covered by default; a
  route-inventory test checks that no route escapes it.
* **The actor is the token's, not the request's.** Edits, approvals and paid
  runs record the authenticated actor; a `created_by` / `actor` sent in the
  body is ignored when a token identified the caller (`acting_as`).
"""

from __future__ import annotations

import hashlib
import hmac

from fastapi import HTTPException, Request, status

from app.config import Settings, get_settings

__all__ = ["acting_as", "authenticate", "digest", "optional_actor", "require_auth"]


def digest(token: str) -> str:
    """The SHA-256 hex digest configured for `token`."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def authenticate(authorization: str | None, settings: Settings) -> str | None:
    """The actor a bearer header identifies, or `None` when it identifies no one."""
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    presented = digest(token)
    found: str | None = None
    # Every configured digest is compared, so timing does not reveal which
    # actor (or whether any) matched early.
    for actor, expected in settings.auth_tokens.items():
        if hmac.compare_digest(presented, expected):  # normalized by Settings
            found = actor
    return found


def _unauthenticated(message: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        detail={"code": "unauthenticated", "message": message},
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_auth(request: Request) -> str | None:
    """Router dependency: refuse an unauthenticated request when auth is on.

    Leaves the actor (or `None` when auth is off) on `request.state.actor`.
    """
    settings = get_settings()
    actor = authenticate(request.headers.get("authorization"), settings)
    if settings.auth_required and actor is None:
        raise _unauthenticated(
            "sign in: send 'Authorization: Bearer <token>' with a token issued to you"
        )
    request.state.actor = actor
    return actor


def optional_actor(request: Request) -> str | None:
    """The actor a valid token identifies, without refusing anyone."""
    return authenticate(request.headers.get("authorization"), get_settings())


def acting_as(request: Request, claimed: str | None) -> str | None:
    """Who an authored act is recorded under.

    The authenticated actor when there is one - whatever the body claimed - and
    the claimed value only when auth is off (development).
    """
    actor = getattr(request.state, "actor", None)
    return actor if actor is not None else claimed

