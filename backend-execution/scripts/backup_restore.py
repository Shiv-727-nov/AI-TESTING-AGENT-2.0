"""Persistent Evidence & Storage Lifecycle CLI (Backup, Restore, Retention Cleanup)."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.settings import get_settings
from storage.evidence_store import get_evidence_store


def main() -> int:
    parser = argparse.ArgumentParser(description="Perigee Evidence Storage Backup/Restore/Cleanup Tool")
    sub = parser.add_subparsers(dest="command", required=True)

    b_p = sub.add_parser("backup", help="Archive persistent evidence volume into .tar.gz")
    b_p.add_argument("--output", required=True, help="Output .tar.gz archive path")

    r_p = sub.add_parser("restore", help="Restore evidence archive safely into persistent volume")
    r_p.add_argument("--archive", required=True, help="Input .tar.gz archive path")

    c_p = sub.add_parser("cleanup", help="Remove run evidence older than retention days")
    c_p.add_argument("--days", type=int, default=None, help="Retention days override")

    args = parser.parse_args()
    settings = get_settings()
    store = get_evidence_store()

    if args.command == "backup":
        out = store.backup_to_archive(args.output)
        print(f"Backed up evidence store ({store.root_dir}) -> {out}")
        return 0
    if args.command == "restore":
        count = store.restore_from_archive(args.archive)
        print(f"Restored {count} artifact files into {store.root_dir}")
        return 0
    if args.command == "cleanup":
        days = args.days if args.days is not None else settings.evidence_retention_days
        removed = store.cleanup_expired_runs(days)
        print(f"Cleaned up {removed} expired run directories older than {days} days")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
