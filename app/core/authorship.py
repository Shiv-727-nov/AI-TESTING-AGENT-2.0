"""Who an AI-generated artifact is attributed to.

An AI-generated flow or test suite is written by the model, whoever pressed the
button. The audit trail must never record AI output as a human's work: the
2026-12-08 review found every generated suite stored as `human:qa-lead`
because the web app sent that string as `created_by`. The person who asked is
kept beside the model rather than in its place.
"""

from __future__ import annotations

__all__ = ["ai_author"]

_MAX_AUTHOR_LENGTH = 255  # flow_versions.created_by / test_case_versions.created_by


def ai_author(requested_by: str | None, model: str | None) -> str:
    """`ai:<model>`, plus `(requested by <who>)` when a caller named someone."""
    requested = (requested_by or "").strip()
    if requested.startswith("ai:"):
        return requested[:_MAX_AUTHOR_LENGTH]
    author = f"ai:{model or 'unknown'}"
    if requested:
        author = f"{author} (requested by {requested})"
    return author[:_MAX_AUTHOR_LENGTH]
