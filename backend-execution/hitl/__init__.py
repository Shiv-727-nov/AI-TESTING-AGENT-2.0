"""Human-in-the-Loop (HITL) Authentication & Verification Subsystem."""

from hitl.detector import (
    AuthChallengeState,
    VerificationCheckResult,
    check_verification_succeeded,
    inspect_auth_challenge,
)
from hitl.manager import HitlCommand, HitlManager, HitlSession, get_hitl_manager
from hitl.transport import (
    HitlTransport,
    InMemoryHitlTransport,
    RedisHitlTransport,
    extract_capability_token,
    generate_capability_token,
    get_hitl_transport,
    hash_capability_token,
    reset_hitl_transport,
    verify_capability_token,
)

__all__ = [
    "AuthChallengeState",
    "HitlCommand",
    "HitlManager",
    "HitlSession",
    "HitlTransport",
    "InMemoryHitlTransport",
    "RedisHitlTransport",
    "VerificationCheckResult",
    "check_verification_succeeded",
    "extract_capability_token",
    "generate_capability_token",
    "get_hitl_manager",
    "get_hitl_transport",
    "hash_capability_token",
    "inspect_auth_challenge",
    "reset_hitl_transport",
    "verify_capability_token",
]
