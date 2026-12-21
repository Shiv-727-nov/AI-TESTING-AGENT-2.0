"""Demo API layer for the M1 + M2 walkthrough.

Adds no business logic: the endpoints call the existing ingestion service and
ORM models. Disable it with `DEMO_API_ENABLED=false`.
"""

from app.demo.router import router

__all__ = ["router"]
