"""Make the migrated schema match db/models.py; add the HITL token expiry.

Review items R-R12 and R-R7.

- Migration 0001 left out the indexes the models declare with `index=True`
  (every `run_id` foreign key, `execution_runs.status`, `.target_id`,
  `.idempotency_key`), so a migrated database had none of them while a
  `create_all` one did.
- `target_sites.normalized_origin` was unique twice: an inline UNIQUE
  constraint and the unique index `ix_target_sites_normalized_origin`. The
  model declares the index only. Likewise `execution_runs.idempotency_key`
  had an inline UNIQUE constraint where the model declares a unique index.
- `execution_runs.hitl_capability_expires_at`: run-level HITL tokens now
  expire.

Revision ID: 0004_schema_matches_models
Revises: 0003_hitl_security_and_redis
Create Date: 2026-12-08
"""

from alembic import op
import sqlalchemy as sa

revision = "0004_schema_matches_models"
down_revision = "0003_hitl_security_and_redis"
branch_labels = None
depends_on = None

#: (index name, table, columns, unique) the models declare and 0001 did not create.
_MISSING_INDEXES = [
    ("ix_execution_runs_target_id", "execution_runs", ["target_id"], False),
    ("ix_execution_runs_status", "execution_runs", ["status"], False),
    ("ix_execution_runs_idempotency_key", "execution_runs", ["idempotency_key"], True),
    ("ix_discovered_pages_run_id", "discovered_pages", ["run_id"], False),
    ("ix_engine_executions_run_id", "engine_executions", ["run_id"], False),
    ("ix_test_results_run_id", "test_results", ["run_id"], False),
    ("ix_security_findings_run_id", "security_findings", ["run_id"], False),
    ("ix_performance_metrics_run_id", "performance_metrics", ["run_id"], False),
    ("ix_evidence_artifacts_run_id", "evidence_artifacts", ["run_id"], False),
]

#: Inline single-column UNIQUE constraints 0001 created that the models express as unique indexes.
_REDUNDANT_UNIQUES = [
    ("target_sites", "normalized_origin"),
    ("execution_runs", "idempotency_key"),
]


def _drop_inline_unique(table: str, column: str) -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    matches = [
        uc for uc in inspector.get_unique_constraints(table) if list(uc.get("column_names") or []) == [column]
    ]
    if not matches:
        return
    if bind.dialect.name == "sqlite":
        # SQLite cannot drop a constraint in place, and an inline one has no
        # name: recreate the table, naming reflected constraints so the
        # unwanted one can be addressed.
        convention = {"uq": "uq_%(table_name)s_%(column_0_name)s"}
        with op.batch_alter_table(table, recreate="always", naming_convention=convention) as batch:
            batch.drop_constraint(f"uq_{table}_{column}", type_="unique")
        return
    for uc in matches:
        if uc.get("name"):
            op.drop_constraint(uc["name"], table, type_="unique")


def upgrade() -> None:
    for table, column in _REDUNDANT_UNIQUES:
        _drop_inline_unique(table, column)

    for name, table, columns, unique in _MISSING_INDEXES:
        op.create_index(name, table, columns, unique=unique)

    op.add_column(
        "execution_runs",
        sa.Column("hitl_capability_expires_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    for name, table, _columns, _unique in reversed(_MISSING_INDEXES):
        op.drop_index(name, table_name=table)
    # Batch mode so this also works on SQLite. Uniqueness of idempotency_key
    # goes back to a constraint; normalized_origin keeps its unique index.
    with op.batch_alter_table("execution_runs") as batch:
        batch.drop_column("hitl_capability_expires_at")
        batch.create_unique_constraint("uq_execution_runs_idempotency_key", ["idempotency_key"])
