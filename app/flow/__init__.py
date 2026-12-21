"""Flow reconstruction (M3).

    SourceSegments -> prompt -> LLM -> Flow JSON -> traceability validation
      -> FlowVersion

`prompt.py` is pure text assembly: importing this package pulls in no
SQLAlchemy, no FastAPI and no vendor SDK. Traceability validation and the
DB-aware service arrive in later steps and will be exported lazily, the way
`app.ingestion` does it, so that this guarantee survives.
"""

from app.flow.prompt import (
    DEFAULT_MAX_SEGMENTS,
    PROMPT_VERSION,
    STAGE1_PROMPT_VERSION,
    STAGE1_SYSTEM_PROMPT,
    STAGE2_PROMPT_VERSION,
    STAGE2_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TRACEABILITY_RULES,
    FlowPrompt,
    FlowPromptContext,
    build_flow_prompt,
    build_stage1_prompt,
    build_stage2_prompt,
    order_segments,
    render_segment,
    render_segments,
)
from app.flow.staged import (
    FlowDraft,
    NavigationPlan,
    assemble_flow,
    build_navigation_model,
)

__all__ = [
    "DEFAULT_MAX_SEGMENTS",
    "PROMPT_VERSION",
    "STAGE1_PROMPT_VERSION",
    "STAGE1_SYSTEM_PROMPT",
    "STAGE2_PROMPT_VERSION",
    "STAGE2_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "TRACEABILITY_RULES",
    "FlowDraft",
    "FlowPrompt",
    "FlowPromptContext",
    "NavigationPlan",
    "assemble_flow",
    "build_flow_prompt",
    "build_navigation_model",
    "build_stage1_prompt",
    "build_stage2_prompt",
    "order_segments",
    "render_segment",
    "render_segments",
]
