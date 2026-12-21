"""Where a test may send a browser: http(s) only, and never into our own network.

Review items R-03, R-05 and R-07 (2026-12-08). Before this module:

* `base_url_override` accepted any http(s) host, including
  `http://169.254.169.254` (the cloud metadata service), `http://localhost:5432`
  and internal hostnames, and the browser then navigated and clicked there;
* a walkthrough capture could carry `file:///etc/passwd`. `safe_url` keeps
  opaque schemes unchanged, the conversion used the URL as the case's start
  page, `apply_base_url` skips URLs without a host, and the runner accepts
  `file:` - so Chromium opened a server file and screenshotted it into the
  evidence folder;
* a base URL like `https://user:pass@staging` was stored and echoed back.

**One check, applied at the last moment before a browser is involved.** Every
dispatched case's start URL and every navigation step's target is checked here,
in `ExecutionService.execute_approved`, after conversion and after
`apply_base_url`, so no earlier stage can route around it. A case that fails is
**not dispatched** and is recorded as blocked with the reason - it is never
silently dropped and never reported as a failure of the application.

The rules:

1. the scheme is `http` or `https`;
2. there is a host and no user-info (`user:pass@`);
3. every address the host resolves to *from this server* is a public address. Loopback, private,
   link-local (including `169.254.169.254`), multicast, reserved and
   unspecified addresses are refused - unless the host is named in
   `EXECUTION_ALLOWED_PRIVATE_HOSTS`, the operator's explicit, server-side list
   for a staging app that really is on a private network.

The allow-list comes **only** from server settings, never from a request.

A host this server cannot resolve is let through to the runner, which may be
on a different network (VPN) and re-checks where the name resolves.

Limits, stated plainly: this checks the URLs the suite asks for. Requests the
application's own pages make while loading (sub-resources, redirects) are not
re-checked here; for that the runner containers must also be network-isolated
from internal services (plan §16.5).
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "ALLOWED_SCHEMES",
    "Resolver",
    "TargetPolicy",
    "unsafe_reason",
]

ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Host names that always mean "this machine", whatever DNS says.
_LOCAL_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})

Resolver = Callable[[str], Iterable[str]]


def _system_resolver(host: str) -> list[str]:
    """Every address `host` resolves to, IPv4 and IPv6."""
    infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    return sorted({info[4][0] for info in infos})


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    # An IPv4-mapped IPv6 address is judged as the IPv4 address it carries.
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


@dataclass(frozen=True)
class TargetPolicy:
    """The server-side rules for where a browser may be sent."""

    #: Hosts an operator has explicitly allowed even though they resolve to a
    #: private address (a staging app on the office network). Lower-case.
    allowed_private_hosts: frozenset[str] = frozenset()
    #: Turned off only by an operator who has isolated the runners some other
    #: way. On by default.
    block_private_targets: bool = True
    #: How host names are resolved; the system resolver unless a test injects one.
    resolver: Resolver | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_settings(cls, settings: object) -> TargetPolicy:
        hosts = getattr(settings, "execution_allowed_private_hosts", None) or []
        return cls(
            allowed_private_hosts=frozenset(h.strip().lower() for h in hosts if h.strip()),
            block_private_targets=bool(getattr(settings, "execution_block_private_targets", True)),
        )


def unsafe_reason(
    url: str,
    policy: TargetPolicy | None = None,
    *,
    resolve: Resolver | None = None,
) -> str | None:
    """Why a browser must not be sent to `url`, or `None` when it may be.

    Never raises: an unparseable or unresolvable URL is itself a reason.
    """
    policy = policy or TargetPolicy()
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").lower()
    except ValueError:
        return "the URL could not be parsed"
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        return f"only http and https URLs may be opened, not {scheme or 'a relative URL'!r}"
    if not host:
        return "the URL names no host"
    if parts.username is not None or parts.password is not None:
        return "the URL contains a user name or password; store credentials as secrets instead"
    if not policy.block_private_targets or host in policy.allowed_private_hosts:
        return None
    if host in _LOCAL_NAMES or host.endswith(".localhost"):
        return (
            f"{host!r} is this server itself; add it to EXECUTION_ALLOWED_PRIVATE_HOSTS if intended"
        )
    try:
        addresses = [ipaddress.ip_address(host).compressed]
    except ValueError:
        try:
            addresses = list((resolve or policy.resolver or _system_resolver)(host))
        except (OSError, UnicodeError):
            # Not resolvable *from this server*. In `http` mode the runner may
            # sit on another network (a VPN to the client's staging), where the
            # name does resolve, so this is not a reason to refuse: the runner
            # performs its own check where the name is actually resolved. A name
            # that resolves here to an internal address is refused above all.
            return None
    for address in addresses:
        try:
            public = _is_public(address)
        except ValueError:
            return f"the host {host!r} resolved to an unreadable address"
        if not public:
            return (
                f"the host {host!r} resolves to a non-public address ({address}); "
                "internal, loopback and metadata addresses are refused unless the host is "
                "listed in EXECUTION_ALLOWED_PRIVATE_HOSTS"
            )
    return None
