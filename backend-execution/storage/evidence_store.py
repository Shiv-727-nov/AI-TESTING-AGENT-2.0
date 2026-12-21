"""Persistent Evidence Storage Layer (Docker Named Volume / Local + Object-Store Interface).

Separates ephemeral temp scratch directories from persistent evidence storage under
EVIDENCE_ROOT (e.g. Docker volume `/data/evidence`), writes artifacts atomically,
enforces path traversal safety, and provides retention cleanup + backup/restore.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import shutil
import tarfile
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from core.logging_config import get_logger
from core.security import safe_join_within_base, safe_path_segment
from core.settings import get_settings

logger = get_logger("storage")


@dataclass
class StoredArtifact:
    artifact_id: str
    run_id: str
    test_id: Optional[str]
    kind: str
    relative_key: str
    storage_backend: str
    content_type: str
    size_bytes: int
    sha256: str
    public_url: str


class EvidenceStore(ABC):
    """Abstract storage interface so future S3/GCS backends drop in without engine changes."""

    @abstractmethod
    def save_bytes(
        self,
        run_id: str,
        relative_path: str,
        data: bytes,
        *,
        kind: str = "artifact",
        test_id: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> StoredArtifact:
        raise NotImplementedError

    def save_json(
        self,
        run_id: str,
        relative_path: str,
        payload: Any,
        *,
        kind: str = "json",
        test_id: Optional[str] = None,
    ) -> StoredArtifact:
        raw = json.dumps(payload, indent=2, default=str).encode("utf-8")
        return self.save_bytes(
            run_id,
            relative_path,
            raw,
            kind=kind,
            test_id=test_id,
            content_type="application/json",
        )

    @abstractmethod
    def save_file(
        self,
        run_id: str,
        relative_path: str,
        src_path: str,
        *,
        kind: str = "artifact",
        test_id: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> StoredArtifact:
        raise NotImplementedError

    @abstractmethod
    def read_bytes(self, relative_key: str) -> bytes:
        raise NotImplementedError

    @abstractmethod
    def resolve_path(self, relative_key: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def exists(self, relative_key: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def is_writable(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def cleanup_expired_runs(self, retention_days: int) -> int:
        raise NotImplementedError

    @abstractmethod
    def backup_to_archive(self, archive_path: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def restore_from_archive(self, archive_path: str) -> int:
        raise NotImplementedError


class LocalVolumeEvidenceStore(EvidenceStore):
    """Docker-volume / filesystem persistent evidence store with atomic writes."""

    def __init__(self, root_dir: Optional[str] = None, backend_name: str = "docker_volume") -> None:
        settings = get_settings()
        self.root_dir = os.path.abspath(root_dir or settings.evidence_root)
        self.backend_name = backend_name
        os.makedirs(self.root_dir, exist_ok=True)

    def _run_key(self, run_id: str, relative_path: str) -> str:
        clean_run = safe_path_segment(run_id)
        rel = relative_path.replace("\\", "/").lstrip("/")
        if any(part in (".", "..") for part in rel.split("/")):
            # Callers build these from client data; never let one climb out of
            # its run folder (R-R2).
            raise ValueError(f"Unsafe evidence path: {relative_path!r}")
        if rel.startswith(f"runs/{clean_run}/"):
            return rel
        return f"runs/{clean_run}/{rel}"

    def resolve_path(self, relative_key: str) -> str:
        parts = [p for p in relative_key.replace("\\", "/").split("/") if p]
        return safe_join_within_base(self.root_dir, *parts)

    def exists(self, relative_key: str) -> bool:
        try:
            return os.path.exists(self.resolve_path(relative_key))
        except ValueError:
            return False

    def is_writable(self) -> bool:
        try:
            os.makedirs(self.root_dir, exist_ok=True)
            probe = os.path.join(self.root_dir, f".health_{uuid.uuid4().hex[:8]}")
            with open(probe, "wb") as f:
                f.write(b"ok")
            os.remove(probe)
            return True
        except Exception as exc:
            logger.error("Evidence store health check failed", extra={"extra_data": {"error": str(exc)}})
            return False

    def _write_atomic(self, dest_path: str, data: bytes) -> None:
        parent = os.path.dirname(dest_path)
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def save_bytes(
        self,
        run_id: str,
        relative_path: str,
        data: bytes,
        *,
        kind: str = "artifact",
        test_id: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> StoredArtifact:
        rel_key = self._run_key(run_id, relative_path)
        dest_path = self.resolve_path(rel_key)
        self._write_atomic(dest_path, data)
        digest = hashlib.sha256(data).hexdigest()
        guessed_ct, _ = mimetypes.guess_type(dest_path)
        return StoredArtifact(
            artifact_id=f"art_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            test_id=test_id,
            kind=kind,
            relative_key=rel_key,
            storage_backend=self.backend_name,
            content_type=content_type or guessed_ct or "application/octet-stream",
            size_bytes=len(data),
            sha256=digest,
            public_url=f"/evidence/{rel_key}",
        )

    def save_file(
        self,
        run_id: str,
        relative_path: str,
        src_path: str,
        *,
        kind: str = "artifact",
        test_id: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> StoredArtifact:
        with open(src_path, "rb") as f:
            data = f.read()
        return self.save_bytes(
            run_id,
            relative_path,
            data,
            kind=kind,
            test_id=test_id,
            content_type=content_type,
        )

    def read_bytes(self, relative_key: str) -> bytes:
        path = self.resolve_path(relative_key)
        with open(path, "rb") as f:
            return f.read()

    def cleanup_expired_runs(self, retention_days: int) -> int:
        runs_dir = os.path.join(self.root_dir, "runs")
        if not os.path.isdir(runs_dir):
            return 0
        cutoff = time.time() - (max(1, retention_days) * 86400)
        removed = 0
        for entry in os.scandir(runs_dir):
            if not entry.is_dir():
                continue
            try:
                if entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry.path, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
        return removed

    def backup_to_archive(self, archive_path: str) -> str:
        abs_archive = os.path.abspath(archive_path)
        os.makedirs(os.path.dirname(abs_archive), exist_ok=True)
        with tarfile.open(abs_archive, "w:gz") as tar:
            for item in os.scandir(self.root_dir):
                if item.name.startswith(".health_"):
                    continue
                tar.add(item.path, arcname=item.name)
        return abs_archive

    def restore_from_archive(self, archive_path: str) -> int:
        os.makedirs(self.root_dir, exist_ok=True)
        restored = 0
        base = os.path.abspath(self.root_dir)
        with tarfile.open(archive_path, "r:gz") as tar:
            for member in tar.getmembers():
                target = safe_join_within_base(base, *member.name.replace("\\", "/").split("/"))
                if member.isdir():
                    os.makedirs(target, exist_ok=True)
                elif member.isfile():
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    src = tar.extractfile(member)
                    if src is not None:
                        self._write_atomic(target, src.read())
                        restored += 1
        return restored


def get_evidence_store(root_dir: Optional[str] = None) -> EvidenceStore:
    settings = get_settings()
    return LocalVolumeEvidenceStore(
        root_dir=root_dir or settings.evidence_root,
        backend_name=settings.storage_backend,
    )
