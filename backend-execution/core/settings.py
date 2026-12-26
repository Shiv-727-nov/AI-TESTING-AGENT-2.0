"""Environment-driven application settings for Perigee Phase 2."""

import os
from functools import lru_cache
from typing import List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

_BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# This service's OWN `.env`, by absolute path. A bare `load_dotenv()` searches
# upward from the calling module, so in the integrated layout - where this
# service sits inside the Phase 1 repository - a missing
# `backend-execution/.env` makes it find the Phase 1 one instead. That file sets
# `DATABASE_URL` to the Phase 1 PostgreSQL database, whose schema is not this
# service's, and `init_db()` would create the Perigee tables inside it and put
# Phase 1's `alembic check` permanently into drift.
#
# `override=False` keeps real environment variables winning, as before, so
# Docker and CI are unaffected.
load_dotenv(os.path.join(_BACKEND_ROOT, ".env"), override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_list(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


class Settings(BaseModel):
    """Centralized settings populated from environment variables."""

    env: str = "development"
    port: int = 8000
    log_level: str = "INFO"

    database_url: str = Field(
        default_factory=lambda: f"sqlite:///{os.path.join(_BACKEND_ROOT, 'data', 'perigee.db').replace(os.sep, '/')}"
    )
    storage_backend: str = "docker_volume"
    evidence_root: str = Field(default_factory=lambda: os.path.join(_BACKEND_ROOT, "evidence"))
    temp_work_dir: Optional[str] = None

    cors_allowed_origins: List[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    allow_localhost_targets: bool = True
    allow_private_network_targets: bool = False
    allow_client_external_override: bool = True
    allowed_target_hosts: List[str] = Field(default_factory=list)
    default_verify_tls: bool = True

    max_upload_bytes: int = 10 * 1024 * 1024
    max_tests_per_run: int = 200
    max_crawl_pages: int = 25
    worker_concurrency: int = 2
    browser_workers: int = 3
    job_lease_seconds: int = 600
    max_job_retries: int = 2
    evidence_retention_days: int = 30
    start_embedded_worker: bool = True

    #: Server-side ceilings a request's own `safety` block can lower but never
    #: raise (review item R-23): `max_vus` used to be whatever
    #: the request said.
    load_test_max_vus: int = 100
    load_test_max_duration_seconds: int = 600

    zap_api_url: str = ""
    zap_api_key: str = ""
    zap_allow_active_scan: bool = False
    zap_scan_timeout_seconds: int = 180
    hitl_enabled: bool = True
    hitl_timeout_seconds: int = 300
    hitl_token_ttl_seconds: int = 900
    redis_url: str = ""

    #: Bearer-token auth for every route but health and the HITL routes
    #: (review item R-01). Only SHA-256 hex digests of accepted tokens are
    #: configured; the tokens themselves are never stored here.
    auth_required: bool = False
    api_token_digests: List[str] = Field(default_factory=list)
    #: Server-side directory a request may name a Playwright storage-state file
    #: in (R-R7). Empty: requests must send storage-state content instead.
    storage_state_dir: str = ""

    @property
    def is_prod(self) -> bool:
        return self.env == "production"

    @classmethod
    def from_env(cls) -> "Settings":
        env_name = (os.getenv("APP_ENV") or os.getenv("ENV") or "development").strip().lower()
        is_prod = env_name == "production"

        default_db_path = os.path.join(_BACKEND_ROOT, "data", "perigee.db").replace(os.sep, "/")
        default_ev_path = os.path.join(_BACKEND_ROOT, "evidence")
        ev_root = os.path.abspath(os.getenv("EVIDENCE_DIR") or default_ev_path)

        return cls(
            env=env_name,
            port=_env_int("PORT", 8000, minimum=1),
            log_level=(os.getenv("LOG_LEVEL") or "INFO").strip().upper(),
            database_url=(os.getenv("DATABASE_URL") or f"sqlite:///{default_db_path}").strip(),
            storage_backend=(os.getenv("STORAGE_BACKEND") or "docker_volume").strip().lower(),
            evidence_root=ev_root,
            temp_work_dir=(os.getenv("TEMP_WORK_DIR") or "").strip() or None,
            cors_allowed_origins=_env_list(
                "CORS_ALLOWED_ORIGINS",
                [] if is_prod else ["http://localhost:3000", "http://127.0.0.1:3000"],
            ),
            allow_localhost_targets=_env_bool("ALLOW_LOCALHOST_TARGETS", not is_prod),
            allow_private_network_targets=_env_bool("ALLOW_PRIVATE_NETWORK_TARGETS", False),
            allow_client_external_override=_env_bool("ALLOW_CLIENT_EXTERNAL_OVERRIDE", not is_prod),
            allowed_target_hosts=[h.lower() for h in _env_list("ALLOWED_TARGET_HOSTS", [])],
            default_verify_tls=_env_bool("DEFAULT_VERIFY_TLS", True),
            max_upload_bytes=_env_int("MAX_UPLOAD_BYTES", 10 * 1024 * 1024, minimum=1024),
            max_tests_per_run=_env_int("MAX_TESTS_PER_RUN", 200, minimum=1),
            max_crawl_pages=_env_int("MAX_CRAWL_PAGES", 25, minimum=1),
            worker_concurrency=_env_int("WORKER_CONCURRENCY", 2, minimum=1),
            browser_workers=_env_int("BROWSER_WORKERS", 3, minimum=1),
            job_lease_seconds=_env_int("JOB_LEASE_SECONDS", 600, minimum=30),
            max_job_retries=_env_int("MAX_JOB_RETRIES", 2, minimum=0),
            evidence_retention_days=_env_int("EVIDENCE_RETENTION_DAYS", 30, minimum=1),
            start_embedded_worker=_env_bool("START_EMBEDDED_WORKER", True),
            load_test_max_vus=_env_int("LOAD_TEST_MAX_VUS", 100, minimum=1),
            load_test_max_duration_seconds=_env_int(
                "LOAD_TEST_MAX_DURATION_SECONDS", 600, minimum=1
            ),
            zap_api_url=(os.getenv("ZAP_API_URL") or "").strip(),
            zap_api_key=(os.getenv("ZAP_API_KEY") or "").strip(),
            zap_allow_active_scan=_env_bool("ZAP_ALLOW_ACTIVE_SCAN", False),
            zap_scan_timeout_seconds=_env_int("ZAP_SCAN_TIMEOUT_SECONDS", 180, minimum=10),
            hitl_enabled=_env_bool("HITL_ENABLED", True),
            hitl_timeout_seconds=_env_int("HITL_TIMEOUT_SECONDS", 300, minimum=5),
            hitl_token_ttl_seconds=_env_int("HITL_TOKEN_TTL_SECONDS", 900, minimum=60),
            redis_url=(os.getenv("REDIS_URL") or "").strip(),
            auth_required=_env_bool("AUTH_REQUIRED", is_prod),
            api_token_digests=[d.lower() for d in _env_list("API_TOKENS", [])],
            storage_state_dir=(os.getenv("STORAGE_STATE_DIR") or "").strip(),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
