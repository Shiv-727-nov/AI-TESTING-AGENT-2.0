"""Initial Perigee Phase 2 relational schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-03
"""

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "target_sites",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("normalized_origin", sa.String(length=512), nullable=False, unique=True),
        sa.Column("base_url", sa.String(length=1024), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_target_sites_normalized_origin", "target_sites", ["normalized_origin"], unique=True)

    op.create_table(
        "execution_runs",
        sa.Column("run_id", sa.String(length=64), primary_key=True),
        sa.Column("target_id", sa.String(length=64), sa.ForeignKey("target_sites.id", ondelete="CASCADE"), nullable=False),
        sa.Column("app_url", sa.String(length=1024), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True, unique=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=64), nullable=False),
        sa.Column("requested_payload_json", sa.JSON(), nullable=False),
        sa.Column("browsers_json", sa.JSON(), nullable=False),
        sa.Column("safety_json", sa.JSON(), nullable=False),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("max_retries", sa.Integer(), nullable=False),
        sa.Column("worker_id", sa.String(length=128), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("error_summary", sa.Text(), nullable=False),
    )
    op.create_index("ix_execution_runs_status_created", "execution_runs", ["status", "created_at"])

    op.create_table(
        "discovered_pages",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(length=64), sa.ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False),
        sa.Column("url", sa.String(length=1024), nullable=False),
        sa.Column("canonical_url", sa.String(length=1024), nullable=True),
        sa.Column("path", sa.String(length=512), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("content_type", sa.String(length=128), nullable=False),
        sa.Column("load_time_ms", sa.Float(), nullable=True),
        sa.Column("discovery_source", sa.String(length=64), nullable=False),
        sa.Column("incoming_links_json", sa.JSON(), nullable=False),
        sa.Column("outgoing_links_json", sa.JSON(), nullable=False),
        sa.Column("redirect_chain_json", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.UniqueConstraint("run_id", "url", name="uq_discovered_page_run_url"),
    )

    op.create_table(
        "engine_executions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(length=64), sa.ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False),
        sa.Column("engine_key", sa.String(length=64), nullable=False),
        sa.Column("engine", sa.String(length=32), nullable=False),
        sa.Column("browser", sa.String(length=32), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("engine_mode", sa.String(length=64), nullable=False),
        sa.Column("summary_json", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("run_id", "engine_key", name="uq_engine_exec_run_key"),
    )

    op.create_table(
        "test_results",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(length=64), sa.ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False),
        sa.Column("test_id", sa.String(length=128), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("engine", sa.String(length=32), nullable=False),
        sa.Column("browser_engine", sa.String(length=32), nullable=True),
        sa.Column("page_url", sa.String(length=1024), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("failure_classification", sa.String(length=64), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("steps_json", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=False),
        sa.Column("evidence_refs_json", sa.JSON(), nullable=False),
        sa.Column("feedback_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_test_results_run_engine", "test_results", ["run_id", "engine"])

    op.create_table(
        "security_findings",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(length=64), sa.ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False),
        sa.Column("engine_mode", sa.String(length=64), nullable=False),
        sa.Column("scope", sa.String(length=32), nullable=False),
        sa.Column("affected_url", sa.String(length=1024), nullable=False),
        sa.Column("risk_level", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.String(length=32), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("cwe_id", sa.String(length=32), nullable=False),
        sa.Column("owasp_category", sa.String(length=128), nullable=False),
        sa.Column("evidence", sa.Text(), nullable=False),
        sa.Column("remediation", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "performance_metrics",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(length=64), sa.ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False),
        sa.Column("test_id", sa.String(length=128), nullable=False),
        sa.Column("page_url", sa.String(length=1024), nullable=False),
        sa.Column("engine_mode", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("failure_classification", sa.String(length=64), nullable=False),
        sa.Column("total_requests", sa.Integer(), nullable=False),
        sa.Column("avg_ms", sa.Float(), nullable=True),
        sa.Column("p50_ms", sa.Float(), nullable=True),
        sa.Column("p90_ms", sa.Float(), nullable=True),
        sa.Column("p95_ms", sa.Float(), nullable=True),
        sa.Column("max_ms", sa.Float(), nullable=True),
        sa.Column("error_rate", sa.Float(), nullable=True),
        sa.Column("rps", sa.Float(), nullable=True),
        sa.Column("browser_metrics_json", sa.JSON(), nullable=False),
        sa.Column("threshold_checks_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "evidence_artifacts",
        sa.Column("artifact_id", sa.String(length=64), primary_key=True),
        sa.Column("run_id", sa.String(length=64), sa.ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False),
        sa.Column("test_id", sa.String(length=128), nullable=True),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("relative_key", sa.String(length=1024), nullable=False),
        sa.Column("storage_backend", sa.String(length=64), nullable=False),
        sa.Column("content_type", sa.String(length=128), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("public_url", sa.String(length=1024), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "reports",
        sa.Column("run_id", sa.String(length=64), sa.ForeignKey("execution_runs.run_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("json_key", sa.String(length=1024), nullable=False),
        sa.Column("html_key", sa.String(length=1024), nullable=False),
        sa.Column("pdf_key", sa.String(length=1024), nullable=True),
        sa.Column("completeness_status", sa.String(length=32), nullable=False),
        sa.Column("summary_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("reports")
    op.drop_table("evidence_artifacts")
    op.drop_table("performance_metrics")
    op.drop_table("security_findings")
    op.drop_table("test_results")
    op.drop_table("engine_executions")
    op.drop_table("discovered_pages")
    op.drop_table("execution_runs")
    op.drop_table("target_sites")
