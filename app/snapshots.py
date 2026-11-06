"""Verified append-only daily snapshots; never restores or releases budget reserves."""

import hashlib
import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from app.backup import copy_database


def create_snapshot(directory: Path, destination: Path, *, include_ledger: bool) -> dict:
    started = datetime.now(UTC)
    folder = destination / (started.strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex)
    folder.mkdir(parents=True, mode=0o700, exist_ok=False)
    manifest = {
        "format": "digital-life-snapshot-v1",
        "started_at": started.isoformat(),
        "utc_day": started.date().isoformat(),
        "pair_consistency": "individually_consistent_sqlite_snapshots_not_atomic_pair",
        "restore_policy": "manual_only; never_roll_back_newer_budget_accounting",
        "files": {},
    }
    for filename in ("life.sqlite3", "api-budget.sqlite3") if include_ledger else ("life.sqlite3",):
        target = folder / filename
        copy_database(directory / filename, target)
        target.chmod(0o600)
        content = target.read_bytes()
        manifest["files"][filename] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
    manifest["completed_at"] = datetime.now(UTC).isoformat()
    # A failed/partial set deliberately has no complete manifest and is not
    # advertised as usable. Leave it intact for diagnosis, never delete history.
    temporary = folder / "manifest.pending"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.chmod(0o600)
    temporary.rename(folder / "manifest.json")
    return {"directory": str(folder), **manifest}


def verify_snapshot(folder: Path) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != "digital-life-snapshot-v1":
        raise ValueError("Unknown snapshot format")
    files = manifest.get("files", {})
    if (
        not isinstance(files, dict)
        or not files
        or set(files) - {"life.sqlite3", "api-budget.sqlite3"}
        or "life.sqlite3" not in files
    ):
        raise ValueError("Invalid snapshot file set")
    for name, expected in files.items():
        content = (folder / name).read_bytes()
        if (
            len(content) != expected["bytes"]
            or hashlib.sha256(content).hexdigest() != expected["sha256"]
        ):
            raise ValueError("Snapshot content does not match its manifest")
    return manifest


class DailySnapshots:
    """One-process maintenance helper; failed attempts back off without LLM calls."""

    def __init__(self, directory: Path, destination: Path, *, include_ledger: bool):
        self.directory, self.destination = directory, destination
        self.include_ledger = include_ledger
        self.lock = threading.Lock()
        self.last_attempt = None
        self.completed_day = None
        self.last_result = None
        self.last_error = None

    def ensure_due(self) -> dict | None:
        day = datetime.now(UTC).date().isoformat()
        if self.completed_day == day or not self.lock.acquire(blocking=False):
            return None
        try:
            if self.completed_day == day:
                return None
            if self.last_attempt is not None and time.monotonic() - self.last_attempt < 3600:
                return None
            self.last_attempt = time.monotonic()
            if self.destination.exists():
                for path in sorted(self.destination.glob("*/manifest.json"), reverse=True):
                    try:
                        manifest = json.loads(path.read_text(encoding="utf-8"))
                        if isinstance(manifest, dict) and manifest.get("utc_day") == day:
                            verified = verify_snapshot(path.parent)
                            if (
                                self.include_ledger
                                and "api-budget.sqlite3" not in verified["files"]
                            ):
                                continue
                            self.completed_day = day
                            self.last_result = {"directory": str(path.parent), **verified}
                            self.last_error = None
                            return None
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
            self.last_result = create_snapshot(
                self.directory, self.destination, include_ledger=self.include_ledger
            )
            self.completed_day = day
            self.last_error = None
            return self.last_result
        except Exception:
            self.last_error = "snapshot_failed"
            raise
        finally:
            self.lock.release()
