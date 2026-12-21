"""SQLAlchemy 2.x relational schema for Perigee Phase 2 execution metadata and integrity."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class TargetSiteRecord(Base):
    __tablename__ = "target_sites"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    normalized_origin: Mapped[str] = mapped_column(String(512), unique=True, nullable=False, index=True)
    base_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    runs: Mapped[List["ExecutionRunRecord"]] = relationship(back_populates="target", cascade="all, delete-orphan")


class ExecutionRunRecord(Base):
    __tablename__ = "execution_runs"
    __table_args__ = (
        Index("ix_execution_runs_status_created", "status", "created_at"),
    )

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    target_id: Mapped[str] = mapped_column(ForeignKey("target_sites.id", ondelete="CASCADE"), nullable=False, index=True)
    app_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(128), unique=True, nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False, index=True)
    stage: Mapped[str] = mapped_column(String(64), default="queued", nullable=False)
    requested_payload_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    browsers_json: Mapped[List[str]] = mapped_column(JSON, default=lambda: ["chromium"], nullable=False)
    safety_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    hitl_capability_hash: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    #: When the run's HITL token stops being accepted (R-R7). Set at creation to
    #: now + HITL_TOKEN_TTL_SECONDS and pushed out when a HITL pause starts.
    hitl_capability_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_retries: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    worker_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    error_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)

    target: Mapped["TargetSiteRecord"] = relationship(back_populates="runs")
    pages: Mapped[List["DiscoveredPageRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    engine_executions: Mapped[List["EngineExecutionRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    test_results: Mapped[List["TestResultRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    security_findings: Mapped[List["SecurityFindingRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    performance_metrics: Mapped[List["PerformanceMetricRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    evidence_artifacts: Mapped[List["EvidenceArtifactRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    hitl_sessions: Mapped[List["HitlSessionRecord"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    report: Mapped[Optional["ReportRecord"]] = relationship(back_populates="run", uselist=False, cascade="all, delete-orphan")


class DiscoveredPageRecord(Base):
    __tablename__ = "discovered_pages"
    __table_args__ = (
        UniqueConstraint("run_id", "url", name="uq_discovered_page_run_url"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    url: Mapped[str] = mapped_column(String(1024), nullable=False)
    canonical_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    path: Mapped[str] = mapped_column(String(512), default="/", nullable=False)
    status_code: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    title: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    content_type: Mapped[str] = mapped_column(String(128), default="text/html", nullable=False)
    load_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    discovery_source: Mapped[str] = mapped_column(String(64), default="crawl", nullable=False)
    incoming_links_json: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    outgoing_links_json: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    redirect_chain_json: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)

    run: Mapped["ExecutionRunRecord"] = relationship(back_populates="pages")


class EngineExecutionRecord(Base):
    __tablename__ = "engine_executions"
    __table_args__ = (
        UniqueConstraint("run_id", "engine_key", name="uq_engine_exec_run_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    engine_key: Mapped[str] = mapped_column(String(64), nullable=False)
    engine: Mapped[str] = mapped_column(String(32), nullable=False)
    browser: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    engine_mode: Mapped[str] = mapped_column(String(64), default="default", nullable=False)
    summary_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    run: Mapped["ExecutionRunRecord"] = relationship(back_populates="engine_executions")


class TestResultRecord(Base):
    __tablename__ = "test_results"
    __table_args__ = (
        Index("ix_test_results_run_engine", "run_id", "engine"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    test_id: Mapped[str] = mapped_column(String(128), nullable=False)
    title: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    engine: Mapped[str] = mapped_column(String(32), nullable=False)
    browser_engine: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    page_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    failure_classification: Mapped[str] = mapped_column(String(64), default="none", nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    steps_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    evidence_refs_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    feedback_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    run: Mapped["ExecutionRunRecord"] = relationship(back_populates="test_results")


class SecurityFindingRecord(Base):
    __tablename__ = "security_findings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    engine_mode: Mapped[str] = mapped_column(String(64), nullable=False)
    scope: Mapped[str] = mapped_column(String(32), default="page_specific", nullable=False)
    affected_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    risk_level: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[str] = mapped_column(String(32), default="Medium", nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    cwe_id: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    owasp_category: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    evidence: Mapped[str] = mapped_column(Text, default="", nullable=False)
    remediation: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    run: Mapped["ExecutionRunRecord"] = relationship(back_populates="security_findings")


class PerformanceMetricRecord(Base):
    __tablename__ = "performance_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    test_id: Mapped[str] = mapped_column(String(128), nullable=False)
    page_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    engine_mode: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    failure_classification: Mapped[str] = mapped_column(String(64), default="none", nullable=False)
    total_requests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    avg_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    p50_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    p90_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    p95_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    max_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    browser_metrics_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    threshold_checks_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    run: Mapped["ExecutionRunRecord"] = relationship(back_populates="performance_metrics")


class EvidenceArtifactRecord(Base):
    __tablename__ = "evidence_artifacts"

    artifact_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    test_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    kind: Mapped[str] = mapped_column(String(64), nullable=False)
    relative_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    storage_backend: Mapped[str] = mapped_column(String(64), nullable=False)
    content_type: Mapped[str] = mapped_column(String(128), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    public_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    run: Mapped["ExecutionRunRecord"] = relationship(back_populates="evidence_artifacts")


class HitlSessionRecord(Base):
    __tablename__ = "hitl_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("execution_runs.run_id", ondelete="CASCADE"), nullable=False, index=True)
    test_id: Mapped[str] = mapped_column(String(128), nullable=False)
    browser_engine: Mapped[str] = mapped_column(String(32), nullable=False)
    page_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    intended_url: Mapped[str] = mapped_column(String(1024), default="", nullable=False)
    challenge_kind: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="awaiting_human", nullable=False)
    occurred: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    verification_succeeded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    resumed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    challenge_transitions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    verification_signals_json: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    access_token_hash: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    run: Mapped["ExecutionRunRecord"] = relationship(back_populates="hitl_sessions")


class ReportRecord(Base):
    __tablename__ = "reports"

    run_id: Mapped[str] = mapped_column(ForeignKey("execution_runs.run_id", ondelete="CASCADE"), primary_key=True)
    json_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    html_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    pdf_key: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    completeness_status: Mapped[str] = mapped_column(String(32), default="complete", nullable=False)
    summary_json: Mapped[Dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    run: Mapped["ExecutionRunRecord"] = relationship(back_populates="report")
