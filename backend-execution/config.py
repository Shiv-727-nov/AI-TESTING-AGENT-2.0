"""Backward-compatible configuration facade backed by core.settings."""

import os

from core.settings import get_settings

_settings = get_settings()

TARGET_APP_URL = os.getenv("TARGET_APP_URL", "")
PORT = _settings.port
LOG_LEVEL = _settings.log_level
ENV = _settings.env
DATABASE_URL = _settings.database_url
EVIDENCE_DIR = _settings.evidence_root

