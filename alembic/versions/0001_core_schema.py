"""Step 2 core schema: 10 tables, native enums, current-version partial indexes.

Revision ID: 0001
Revises:
Create Date: 2026-09-15

"""
from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Enum labels are frozen here on purpose: migrations must not import app code.
project_status = postgresql.ENUM(
    "draft", "inputs_ready", "flow_generating", "flow_review", "flow_approved",
    "tests_generating", "tests_review", "tests_approved", "exported",
    name="project_status", create_type=False,
)
processing_run_status = postgresql.ENUM(
    "queued", "running", "succeeded", "failed", "cancelled",
    name="processing_run_status", create_type=False,
)
source_type = postgresql.ENUM(
    "pdf", "docx", "xlsx", "csv", "text", "markdown", "html", "transcript", "audio", "video",
    name="source_type", create_type=False,
)
artifact_origin = postgresql.ENUM(
    "ai_generated", "human_edited", name="artifact_origin", create_type=False
)
artifact_type = postgresql.ENUM("flow", "test_cases", name="artifact_type", create_type=False)
approval_action = postgresql.ENUM(
    "approved", "rejected", "changes_requested", name="approval_action", create_type=False
)
llm_call_status = postgresql.ENUM(
    "pending", "succeeded", "failed", name="llm_call_status", create_type=False
)

ALL_ENUMS = (
    project_status, processing_run_status, source_type, artifact_origin,
    artifact_type, approval_action, llm_call_status,
)

EMPTY_JSONB = sa.text("'{}'::jsonb")


def _id() -> sa.Column:
    return sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False)


def _created_at() -> sa.Column:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def _updated_at() -> sa.Column:
    return sa.Column(
        "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def _create_artifact_version_table(table: str) -> None:
    op.create_table(
        table,
        _id(),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("parent_version_id", sa.Uuid(), nullable=True),
        sa.Column("version_no", sa.Integer(), nullable=False),
        sa.Column("origin", artifact_origin, nullable=False),
        sa.Column("artifact", postgresql.JSONB(), nullable=False),
        sa.Column("created_by", sa.String(255), nullable=False),
        sa.Column("is_current", sa.Boolean(), server_default=sa.false(), nullable=False),
        _created_at(),
        _updated_at(),
        sa.PrimaryKeyConstraint("id", name=op.f(f"pk_{table}")),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], ondelete="CASCADE",
            name=op.f(f"fk_{table}_project_id_projects"),
        ),
        sa.ForeignKeyConstraint(
            ["parent_version_id"], [f"{table}.id"],
            name=op.f(f"fk_{table}_parent_version_id_{table}"),
        ),
        sa.UniqueConstraint(
            "project_id", "version_no", name=op.f(f"uq_{table}_project_id_version_no")
        ),
        sa.CheckConstraint("version_no >= 1", name=op.f(f"ck_{table}_version_no_positive")),
        sa.CheckConstraint(
            "parent_version_id IS NULL OR parent_version_id <> id",
            name=op.f(f"ck_{table}_parent_not_self"),
        ),
    )
    op.create_index(op.f(f"ix_{table}_parent_version_id"), table, ["parent_version_id"])
    # At most one current version per project.
    op.create_index(
        f"uq_{table}_current_per_project", table, ["project_id"],
        unique=True, postgresql_where=sa.text("is_current"),
    )
    op.execute(
        f"CREATE TRIGGER trg_{table}_immutable BEFORE UPDATE ON {table} "
        "FOR EACH ROW EXECUTE FUNCTION forbid_artifact_version_mutation()"
    )


def upgrade() -> None:
    bind = op.get_bind()
    for enum in ALL_ENUMS:
        enum.create(bind, checkfirst=False)

    op.execute(
        """
        CREATE FUNCTION forbid_artifact_version_mutation() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF (NEW.id, NEW.project_id, NEW.parent_version_id, NEW.version_no,
                NEW.origin, NEW.artifact, NEW.created_by, NEW.created_at)
               IS DISTINCT FROM
               (OLD.id, OLD.project_id, OLD.parent_version_id, OLD.version_no,
                OLD.origin, OLD.artifact, OLD.created_by, OLD.created_at) THEN
                RAISE EXCEPTION '% rows are immutable; only is_current may change', TG_TABLE_NAME
                    USING ERRCODE = 'restrict_violation';
            END IF;
            RETURN NEW;
        END;
        $$
        """
    )
    op.execute(
        """
        CREATE FUNCTION forbid_audit_log_mutation() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            RAISE EXCEPTION '% is an append-only audit log', TG_TABLE_NAME
                USING ERRCODE = 'restrict_violation';
        END;
        $$
        """
    )

    op.create_table(
        "websites",
        _id(),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("base_url", sa.String(2048), nullable=False),
        _created_at(),
        _updated_at(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_websites")),
    )

    op.create_table(
        "projects",
        _id(),
        sa.Column("website_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("status", project_status, server_default="draft", nullable=False),
        _created_at(),
        _updated_at(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_projects")),
        sa.ForeignKeyConstraint(
            ["website_id"], ["websites.id"], ondelete="RESTRICT",
            name=op.f("fk_projects_website_id_websites"),
        ),
    )
    op.create_index(op.f("ix_projects_website_id"), "projects", ["website_id"])

    op.create_table(
        "documents",
        _id(),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("filename", sa.String(512), nullable=False),
        sa.Column("source_type", source_type, nullable=False),
        sa.Column("storage_path", sa.String(1024), nullable=False),
        sa.Column("metadata", postgresql.JSONB(), server_default=EMPTY_JSONB, nullable=False),
        _created_at(),
        _updated_at(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], ondelete="CASCADE",
            name=op.f("fk_documents_project_id_projects"),
        ),
    )
    op.create_index(op.f("ix_documents_project_id"), "documents", ["project_id"])

    op.create_table(
        "source_segments",
        _id(),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("segment_id", sa.String(64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("source_type", source_type, nullable=False),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("start_time", sa.Double(), nullable=True),
        sa.Column("end_time", sa.Double(), nullable=True),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("metadata", postgresql.JSONB(), server_default=EMPTY_JSONB, nullable=False),
        _created_at(),
        _updated_at(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_source_segments")),
        sa.ForeignKeyConstraint(
            ["document_id"], ["documents.id"], ondelete="CASCADE",
            name=op.f("fk_source_segments_document_id_documents"),
        ),
        sa.UniqueConstraint("segment_id", name=op.f("uq_source_segments_segment_id")),
        sa.UniqueConstraint(
            "document_id", "ordinal", name=op.f("uq_source_segments_document_id_ordinal")
        ),
        sa.CheckConstraint("ordinal >= 0", name=op.f("ck_source_segments_ordinal_non_negative")),
        sa.CheckConstraint(
            "page IS NULL OR page >= 1", name=op.f("ck_source_segments_page_positive")
        ),
        sa.CheckConstraint(
            "start_time IS NULL OR start_time >= 0",
            name=op.f("ck_source_segments_start_time_non_negative"),
        ),
        sa.CheckConstraint(
            "start_time IS NULL OR end_time IS NULL OR end_time >= start_time",
            name=op.f("ck_source_segments_end_time_after_start_time"),
        ),
    )

    _create_artifact_version_table("flow_versions")
    _create_artifact_version_table("test_case_versions")

    op.create_table(
        "processing_runs",
        _id(),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("status", processing_run_status, server_default="queued", nullable=False),
        sa.Column(
            "input_summary", postgresql.JSONB(), server_default=EMPTY_JSONB, nullable=False
        ),
        sa.Column("flow_version_id", sa.Uuid(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("error_details", postgresql.JSONB(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        _created_at(),
        _updated_at(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_processing_runs")),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], ondelete="CASCADE",
            name=op.f("fk_processing_runs_project_id_projects"),
        ),
        sa.ForeignKeyConstraint(
            ["flow_version_id"], ["flow_versions.id"],
            name=op.f("fk_processing_runs_flow_version_id_flow_versions"),
        ),
    )
    op.create_index(op.f("ix_processing_runs_project_id"), "processing_runs", ["project_id"])
    op.create_index(
        op.f("ix_processing_runs_flow_version_id"), "processing_runs", ["flow_version_id"]
    )

    op.create_table(
        "processing_run_documents",
        sa.Column("processing_run_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.PrimaryKeyConstraint(
            "processing_run_id", "document_id", name=op.f("pk_processing_run_documents")
        ),
        sa.ForeignKeyConstraint(
            ["processing_run_id"], ["processing_runs.id"], ondelete="CASCADE",
            name=op.f("fk_processing_run_documents_processing_run_id_processing_runs"),
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["documents.id"],
            name=op.f("fk_processing_run_documents_document_id_documents"),
        ),
    )
    op.create_index(
        op.f("ix_processing_run_documents_document_id"),
        "processing_run_documents",
        ["document_id"],
    )

    op.create_table(
        "approval_records",
        _id(),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("artifact_type", artifact_type, nullable=False),
        sa.Column("artifact_version_id", sa.Uuid(), nullable=False),
        sa.Column("action", approval_action, nullable=False),
        sa.Column("actor", sa.String(255), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_approval_records")),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], ondelete="RESTRICT",
            name=op.f("fk_approval_records_project_id_projects"),
        ),
    )
    op.create_index(op.f("ix_approval_records_project_id"), "approval_records", ["project_id"])
    op.create_index(
        "ix_approval_records_artifact", "approval_records", ["artifact_type", "artifact_version_id"]
    )
    op.execute(
        "CREATE TRIGGER trg_approval_records_immutable BEFORE UPDATE OR DELETE "
        "ON approval_records FOR EACH ROW EXECUTE FUNCTION forbid_audit_log_mutation()"
    )

    op.create_table(
        "llm_calls",
        _id(),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("processing_run_id", sa.Uuid(), nullable=True),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("purpose", sa.String(64), nullable=False),
        sa.Column("status", llm_call_status, server_default="pending", nullable=False),
        sa.Column(
            "request_metadata", postgresql.JSONB(), server_default=EMPTY_JSONB, nullable=False
        ),
        sa.Column(
            "response_metadata", postgresql.JSONB(), server_default=EMPTY_JSONB, nullable=False
        ),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("error_type", sa.String(128), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        _created_at(),
        _updated_at(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_llm_calls")),
        sa.ForeignKeyConstraint(
            ["project_id"], ["projects.id"], ondelete="CASCADE",
            name=op.f("fk_llm_calls_project_id_projects"),
        ),
        sa.ForeignKeyConstraint(
            ["processing_run_id"], ["processing_runs.id"], ondelete="SET NULL",
            name=op.f("fk_llm_calls_processing_run_id_processing_runs"),
        ),
    )
    op.create_index(op.f("ix_llm_calls_project_id"), "llm_calls", ["project_id"])
    op.create_index(op.f("ix_llm_calls_processing_run_id"), "llm_calls", ["processing_run_id"])


def downgrade() -> None:
    # Dropping a table drops its indexes, constraints and triggers.
    op.drop_table("llm_calls")
    op.drop_table("approval_records")
    op.drop_table("processing_run_documents")
    op.drop_table("processing_runs")
    op.drop_table("test_case_versions")
    op.drop_table("flow_versions")
    op.drop_table("source_segments")
    op.drop_table("documents")
    op.drop_table("projects")
    op.drop_table("websites")

    op.execute("DROP FUNCTION forbid_audit_log_mutation()")
    op.execute("DROP FUNCTION forbid_artifact_version_mutation()")

    bind = op.get_bind()
    for enum in reversed(ALL_ENUMS):
        enum.drop(bind, checkfirst=False)
