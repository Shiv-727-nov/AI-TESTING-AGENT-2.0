"""Defense-in-depth SSRF, DNS-rebinding, redirect, and path-traversal guards."""

import ipaddress
import re
import socket
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple
from urllib.parse import urlparse

from core.logging_config import get_logger, metrics
from core.settings import get_settings

logger = get_logger("security")

_LOOPBACK_NAMES = {"localhost", "localhost.localdomain", "127.0.0.1", "::1"}
_NAT64_WELL_KNOWN_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
_METADATA_HOSTNAMES = {
    "metadata.google.internal",
    "metadata",
    "169.254.169.254",
    "fd00:ec2::254",
}
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,180}$")


class SSRFBlockedError(ValueError):
    """Raised when a target URL or redirect violates SSRF / scope controls."""


def safe_join_within_base(base_dir: str, *parts: str) -> str:
    """Resolve child path under base_dir and reject any directory traversal."""
    base = Path(base_dir).resolve()
    cleaned_parts = [p for p in parts if p]
    if not cleaned_parts:
        raise ValueError("Path segment cannot be empty.")
    candidate = base
    for part in cleaned_parts:
        # Reject drive letters, leading slashes, or null bytes early
        if "\x00" in part or part.startswith(("/", "\\")) or (len(part) >= 2 and part[1] == ":"):
            raise ValueError(f"Unsafe path segment: {part!r}")
        candidate = candidate / part
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Path traversal blocked: {parts!r}")
    return str(resolved)


_UNSAFE_SEGMENT_CHARS_RE = re.compile(r"[^A-Za-z0-9_.-]")


def safe_path_segment(value: object, *, max_length: int = 120) -> str:
    """One file-name segment built from client data (test_id, run_id) (R-R2).

    Anything but letters, digits, `_`, `.` and `-` becomes `_`, and leading dots
    are replaced, so the result can never be `.`, `..`, a hidden name, or hold
    a separator. Never empty.
    """
    cleaned = _UNSAFE_SEGMENT_CHARS_RE.sub("_", str(value or ""))[:max_length]
    stripped = cleaned.lstrip(".")
    cleaned = "_" * (len(cleaned) - len(stripped)) + stripped
    return cleaned or "_"


def is_safe_report_filename(filename: str) -> bool:
    return bool(_SAFE_FILENAME_RE.fullmatch(filename or "")) and ".." not in filename


def _unwrap_embedded_ipv4(ip_obj: ipaddress._BaseAddress) -> ipaddress._BaseAddress:
    """Unwrap IPv4-mapped IPv6 and RFC 6052 NAT64 (64:ff9b::/96) addresses so SSRF
    checks inspect the real destination IPv4 address instead of rejecting public
    websites synthesized by DNS64/NAT64 networks."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            return ip_obj.ipv4_mapped
        if ip_obj in _NAT64_WELL_KNOWN_PREFIX:
            return ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF)
    return ip_obj


def _is_loopback_ip(ip_obj: ipaddress._BaseAddress) -> bool:
    return bool(_unwrap_embedded_ipv4(ip_obj).is_loopback)


def _is_blocked_non_loopback_ip(ip_obj: ipaddress._BaseAddress, allow_private: bool = False) -> Optional[str]:
    eff_ip = _unwrap_embedded_ipv4(ip_obj)
    if eff_ip.is_link_local or str(eff_ip).startswith("169.254."):
        return f"Link-local / cloud metadata IP {eff_ip} is prohibited."
    if eff_ip.is_multicast:
        return f"Multicast IP {eff_ip} is prohibited."
    if eff_ip.is_unspecified:
        return f"Unspecified IP {eff_ip} is prohibited."
    if eff_ip.is_reserved:
        return f"Reserved IP {eff_ip} is prohibited."
    if not allow_private and eff_ip.is_private and not eff_ip.is_loopback:
        return f"Private network IP {eff_ip} is prohibited."
    return None


def _resolve_host_ips(host: str, port: Optional[int]) -> List[ipaddress._BaseAddress]:
    resolved: List[ipaddress._BaseAddress] = []
    infos = None
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            infos = socket.getaddrinfo(host, port or 80, proto=socket.IPPROTO_TCP)
            break
        except socket.gaierror as exc:
            last_exc = exc
            try:
                infos = socket.getaddrinfo(host, port or 80)
                break
            except socket.gaierror as exc2:
                last_exc = exc2
                if attempt == 0:
                    time.sleep(0.25)
    if infos is None:
        raise last_exc or socket.gaierror(f"DNS lookup failed for {host}")
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0]).split("%")[0]
        try:
            resolved.append(ipaddress.ip_address(ip_str))
        except ValueError:
            continue
    return resolved


def validate_target_url(
    target_url: str,
    *,
    allowed_hosts: Optional[List[str]] = None,
    authorized: bool = False,
    allow_external: bool = False,
    require_explicit_scope: bool = True,
    resolve_dns: bool = False,
) -> Tuple[bool, str]:
    """Validate URL syntax, host authorization scope, and SSRF / metadata protections."""
    raw = str(target_url or "").strip()
    if not raw:
        return False, "Target URL is required."

    normalized = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(normalized)

    if parsed.scheme not in ("http", "https"):
        return False, f"Unsupported or unsafe URL scheme: {parsed.scheme!r}. Only http/https allowed."
    if parsed.username or parsed.password:
        return False, "Embedded URL credentials are prohibited."

    host = (parsed.hostname or "").strip().lower().strip("[]")
    if not host:
        return False, f"Invalid target URL host: {target_url!r}"

    if host in _METADATA_HOSTNAMES:
        metrics.inc("ssrf_blocked")
        return False, f"Cloud metadata host {host!r} is prohibited."

    settings = get_settings()
    env_allowed: Set[str] = set(settings.allowed_target_hosts)
    req_allowed: Set[str] = {h.strip().lower() for h in (allowed_hosts or []) if h and h.strip()}
    combined_allowed = env_allowed | req_allowed
    # Only the server's own list may open loopback and private addresses
    # (review item R-03). A request's `allowed_hosts` - which every caller also
    # fills with the target's own host - used to unlock them as well, so any
    # request could aim the runner at an internal service just by naming it.
    # Request hosts still define *scope* (which public hosts may be actively
    # tested), never network reach.
    private_allowed = {h.strip().lower() for h in env_allowed if h and h.strip()}

    # Inspect IP literals directly without waiting for DNS
    literal_ip: Optional[ipaddress._BaseAddress] = None
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_loopback_ip(literal_ip):
            if not settings.allow_localhost_targets and host not in private_allowed:
                metrics.inc("ssrf_blocked")
                return False, f"Loopback target {host!r} is disabled in this environment."
            return True, "Local loopback target allowed."
        blocked_reason = _is_blocked_non_loopback_ip(
            literal_ip,
            allow_private=settings.allow_private_network_targets or (host in private_allowed),
        )
        if blocked_reason:
            metrics.inc("ssrf_blocked")
            return False, blocked_reason
    elif host in _LOOPBACK_NAMES:
        if not settings.allow_localhost_targets and host not in private_allowed:
            metrics.inc("ssrf_blocked")
            return False, f"Loopback target {host!r} is disabled in this environment."
        return True, "Local loopback target allowed."

    if resolve_dns and literal_ip is None:
        try:
            ips = _resolve_host_ips(host, parsed.port)
        except Exception as exc:
            return False, f"DNS resolution failed for {host!r}: {exc}"
        for ip_obj in ips:
            if _is_loopback_ip(ip_obj) and not settings.allow_localhost_targets and host not in private_allowed:
                metrics.inc("ssrf_blocked")
                return False, f"DNS rebinding / loopback resolution blocked for {host!r} -> {ip_obj}."
            blocked_reason = _is_blocked_non_loopback_ip(
                ip_obj,
                allow_private=settings.allow_private_network_targets or (host in private_allowed),
            )
            if blocked_reason:
                metrics.inc("ssrf_blocked")
                return False, f"Resolved IP for {host!r} blocked: {blocked_reason}"

    if not require_explicit_scope:
        return True, "Target host allowed."

    if host in combined_allowed:
        return True, f"Target host {host!r} is in allowed_hosts."

    if authorized and allow_external and settings.allow_client_external_override:
        return True, f"Target host {host!r} explicitly authorized."

    return (
        False,
        f"Target host {host!r} is not authorized for active load/security testing. "
        "Provide safety.allowed_hosts, safety.authorized=true & allow_external=true, "
        "ALLOWED_TARGET_HOSTS env var, or target a local mock/loopback host.",
    )


def assert_url_safe_to_connect(
    target_url: str,
    *,
    allowed_hosts: Optional[List[str]] = None,
    authorized: bool = False,
    allow_external: bool = False,
    require_explicit_scope: bool = False,
) -> None:
    """Resolve DNS right before opening a socket/browser and raise SSRFBlockedError if unsafe."""
    ok, reason = validate_target_url(
        target_url,
        allowed_hosts=allowed_hosts,
        authorized=authorized,
        allow_external=allow_external,
        require_explicit_scope=require_explicit_scope,
        resolve_dns=True,
    )
    if not ok:
        logger.warning("Blocked unsafe outbound target", extra={"extra_data": {"target_url": target_url, "reason": reason}})
        raise SSRFBlockedError(reason)
