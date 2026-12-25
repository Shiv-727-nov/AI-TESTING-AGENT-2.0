"""Version 1 of the production API.

`api_router` aggregates every v1 router under a single `/api/v1` prefix, so the
app factory mounts one object and new resources are added here rather than in
`app.main`.
"""

from fastapi import APIRouter

from app.api.v1.budget import router as budget_router
from app.api.v1.evidence import router as evidence_router
from app.api.v1.execution import router as execution_router
from app.api.v1.feedback_loop import router as feedback_loop_router
from app.api.v1.flow import router as flow_router
from app.api.v1.review import router as review_router
from app.api.v1.tests import router as tests_router
from app.api.v1.tests_review import router as tests_review_router
from app.api.v1.walkthrough import router as walkthrough_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(budget_router)
api_router.include_router(evidence_router)
api_router.include_router(execution_router)
api_router.include_router(feedback_loop_router)
api_router.include_router(flow_router)
api_router.include_router(review_router)
api_router.include_router(tests_router)
api_router.include_router(tests_review_router)
api_router.include_router(walkthrough_router)

__all__ = ["api_router"]
