import sqlite3
from pathlib import Path

import pytest

from app.backup import copy_database
from app.snapshots import DailySnapshots, create_snapshot, verify_snapshot
from app.storage import Store


def data(tmp_path):
    directory = tmp_path / "live"
    store = Store(directory)
    with sqlite3.connect(directory / "api-budget.sqlite3") as db:
        db.execute("CREATE TABLE reservations(id TEXT, amount TEXT)")
        db.execute("INSERT INTO reservations VALUES ('unresolved', '.002')")
    (directory / "never-include-key.txt").write_text("mock private credential outside DB")
    return directory, store.state()["character"]


def test_pair_backup_restore_preserves_identity_and_unresolved_reserves(tmp_path):
    directory, identity = data(tmp_path)
    result = create_snapshot(directory, tmp_path / "backups", include_ledger=True)
    folder = Path(result["directory"])
    manifest = verify_snapshot(folder)
    assert set(manifest["files"]) == {"life.sqlite3", "api-budget.sqlite3"}
    assert sorted(path.name for path in folder.iterdir()) == [
        "api-budget.sqlite3",
        "life.sqlite3",
        "manifest.json",
    ]
    copy_database(folder / "life.sqlite3", tmp_path / "restored" / "life.sqlite3")
    assert Store(tmp_path / "restored").state()["character"] == identity
    with sqlite3.connect(folder / "api-budget.sqlite3") as db:
        assert db.execute("SELECT * FROM reservations").fetchall() == [("unresolved", ".002")]
    assert "not_atomic_pair" in manifest["pair_consistency"]


def test_partial_failure_is_not_a_complete_snapshot_and_source_stays_intact(tmp_path, monkeypatch):
    directory, identity = data(tmp_path)
    original = copy_database

    def failed(source, target):
        if source.name == "api-budget.sqlite3":
            raise OSError("injected disk-full failure")
        original(source, target)

    monkeypatch.setattr("app.snapshots.copy_database", failed)
    with pytest.raises(OSError):
        create_snapshot(directory, tmp_path / "backups", include_ledger=True)
    assert list((tmp_path / "backups").glob("*/manifest.json")) == []
    assert Store(directory).state()["character"] == identity


def test_restart_reuses_verified_daily_set_and_corrupt_copy_is_not_accepted(tmp_path):
    directory, _ = data(tmp_path)
    backup = tmp_path / "backups"
    manager = DailySnapshots(directory, backup, include_ledger=True)
    result = manager.ensure_due()
    assert result and manager.ensure_due() is None
    restarted = DailySnapshots(directory, backup, include_ledger=True)
    assert restarted.ensure_due() is None
    folder = Path(result["directory"])
    (folder / "life.sqlite3").write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        verify_snapshot(folder)
    repaired = DailySnapshots(directory, backup, include_ledger=True).ensure_due()
    assert repaired and repaired["directory"] != result["directory"]
    verify_snapshot(Path(repaired["directory"]))


def test_snapshot_failure_is_visible_and_backs_off_without_deleting_history(tmp_path, monkeypatch):
    directory, identity = data(tmp_path)
    attempts = []

    def unavailable(*args, **kwargs):
        attempts.append(True)
        raise OSError("unavailable backup storage")

    monkeypatch.setattr("app.snapshots.create_snapshot", unavailable)
    manager = DailySnapshots(directory, tmp_path / "backups", include_ledger=True)
    with pytest.raises(OSError):
        manager.ensure_due()
    assert manager.last_error == "snapshot_failed"
    assert manager.ensure_due() is None
    assert attempts == [True]
    assert Store(directory).state()["character"] == identity
