import json
import sqlite3
from pathlib import Path

import pytest

from app.backup import copy_database
from app.storage import Store, bounded_context


def event(store, text, *, provider="openai", at="2026-11-05T12:00:00+00:00", kind="write"):
    with store.transaction() as db:
        store.event(
            db,
            kind,
            "Original title",
            text,
            provider=provider,
            metadata={"project_id": "observatory", "epistemic": "artifact"},
            created_at=at,
        )
        return db.execute("SELECT max(id) FROM events").fetchone()[0]


def test_digest_versions_are_extractive_source_backed_and_idempotent(tmp_path):
    store = Store(tmp_path)
    first_id = event(store, "Original measured result")
    original = store.event_by_id(first_id, "openai")
    first = store.consolidate("openai")
    assert first["version"] == 1
    assert first["source_event_ids"] == [first_id]
    assert first["counts"] == {"write": 1}
    assert first["project_ids"] == ["observatory"]
    assert first["observed_activity"][0]["excerpt"] == "Original measured result"
    assert store.consolidate("openai") is None
    second_id = event(store, "A later result")
    second = store.consolidate("openai")
    assert second["version"] == 2
    assert second["source_event_ids"] == [first_id, second_id]
    assert store.summaries("openai")[1] == first
    assert store.event_by_id(first_id, "openai") == original
    with pytest.raises(sqlite3.IntegrityError, match="immutable"), store.transaction() as db:
        db.execute("UPDATE summaries SET version=99")
    with pytest.raises(sqlite3.IntegrityError, match="immutable"), store.transaction() as db:
        db.execute("DELETE FROM summaries")


def test_historical_days_weeks_no_imagined_downtime_and_provider_separation(tmp_path):
    store = Store(tmp_path)
    a = event(store, "old", at="2026-10-02T22:00:00+00:00")
    b = event(store, "new", at="2026-11-05T12:00:00+00:00")
    fake_id = event(store, "simulation", provider="fake")
    store.consolidate("openai", "day")
    days = store.summaries("openai")
    assert {day["period_start"] for day in days} == {"2026-10-02", "2026-11-05"}
    assert {source for day in days for source in day["source_event_ids"]} == {a, b}
    store.consolidate("openai", "week")
    weeks = [row for row in store.summaries("openai") if row["period"] == "week"]
    assert {week["period_start"] for week in weeks} == {"2026-09-28", "2026-11-02"}
    assert all(week["source_count"] == 1 for week in weeks)
    assert not store.summaries("fake")
    fake = store.consolidate("fake")
    assert fake["source_event_ids"] == [fake_id]
    assert store.event_by_id(fake_id, "openai") is None
    assert store.consolidate("openai", "week") is None


def test_late_arriving_old_event_revises_only_its_calendar_bucket(tmp_path):
    store = Store(tmp_path)
    event(store, "old", at="2026-10-02T22:00:00+00:00")
    event(store, "new", at="2026-11-05T12:00:00+00:00")
    store.consolidate("openai")
    event(store, "old correction", at="2026-10-02T23:00:00+00:00")
    revised = store.consolidate("openai")
    assert revised["period_start"] == "2026-10-02"
    assert revised["version"] == 2
    assert revised["source_count"] == 2
    assert len(store.summaries("openai")) == 3


def test_latest_only_keeps_older_days_and_weeks_in_context(tmp_path):
    store = Store(tmp_path)
    event(store, "earliest", at="2026-10-02T22:00:00+00:00")
    store.consolidate("openai")
    store.consolidate("openai", "week")
    for i in range(25):
        event(store, f"current update {i}", at="2026-11-05T12:00:00+00:00")
        store.consolidate("openai")
        store.consolidate("openai", "week")
    latest = store.summaries("openai", latest_only=True)
    assert len(latest) == 4
    assert len(store.summaries("openai", limit=100)) == 52
    assert {row["period_start"] for row in latest} == {
        "2026-10-02",
        "2026-09-28",
        "2026-11-05",
        "2026-11-02",
    }
    assert len(store.context("openai")["summaries"]) == 4
    assert store.summaries("fake", latest_only=True) == []


def test_old_memory_retrieved_autonomously_after_thousand_events(tmp_path):
    store = Store(tmp_path)
    source = event(store, "Astrolabe calibration observation")
    with store.transaction() as db:
        for i in range(1000):
            store.event(db, "rest", "Pause", f"Pause {i}", provider="openai")
        db.execute(
            "INSERT INTO projects VALUES (?,?,?,?,?,?)",
            ("observatory", "Astrolabe", "Current work", "active", "2026-11-05", "openai"),
        )
    context = store.context("openai")
    assert source not in [row["id"] for row in context["events"]]
    assert source in [row["id"] for row in context["memory"]]
    assert store.event_by_id(source, "openai")["detail"] == "Astrolabe calibration observation"
    assert store.search('" OR *', "openai") == []
    assert store.search("Astrolabe", "fake") == []


def test_history_cursor_original_lookup_and_bounded_project_previews(tmp_path):
    store = Store(tmp_path)
    for i in range(7):
        event(store, str(i))
    with store.transaction() as db:
        for i in range(25):
            db.execute(
                "INSERT INTO projects VALUES (?,?,?,?,?,?)",
                (
                    str(i),
                    f"Project{i}",
                    "x" * 10000,
                    "active",
                    f"2026-11-{i + 1:02d}",
                    "openai",
                ),
            )
    first = store.history("openai", limit=3)
    second = store.history("openai", before_id=first[-1]["id"], limit=3)
    assert len(first) == len(second) == 3
    assert max(row["id"] for row in second) < min(row["id"] for row in first)
    state = store.state()
    assert len(state["projects"]) == 20
    assert len(state["projects"][0]["content"]) == 6000
    assert state["projects"][0]["content_truncated"]
    assert len(store.project_by_id("24", "openai")["content"]) == 10000
    assert store.project_by_id("24", "fake") is None
    with pytest.raises(ValueError):
        store.history("openai", limit=101)


def test_large_digest_context_bounded_twice_preserves_source_omissions(tmp_path):
    store = Store(tmp_path)
    with store.transaction() as db:
        for i in range(1000):
            store.event(db, "write", "Project", "宇宙🌍" * 100, provider="openai")
    digest = store.consolidate("openai")
    assert digest["source_count"] == 1000
    assert len(store.summaries("openai")[0]["source_event_ids"]) == 1000
    context = bounded_context(store.context("openai"))
    assert len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode()) <= 12000
    assert context["context_truncated"]
    assert context["summaries"][0]["source_ids_truncated"]
    assert len(context["summaries"][0]["source_event_ids"]) <= 8
    assert context["summaries"][0]["source_count"] == 1000


def test_filtered_state_does_not_let_other_provider_records_crowd_out_own_history(tmp_path):
    store = Store(tmp_path)
    own_id = event(store, "Own evidence", provider="openai")
    with store.transaction() as db:
        for i in range(120):
            store.event(db, "write", "Simulated work", str(i), provider="fake")
            db.execute(
                "INSERT INTO projects VALUES (?,?,?,?,?,?)",
                (
                    f"fake-{i}",
                    "Fake project",
                    "fake",
                    "active",
                    "2099-01-01",
                    "fake",
                ),
            )
            db.execute(
                "INSERT INTO messages(role,text,created_at,provider) VALUES (?,?,?,?)",
                (
                    "assistant",
                    "Fake message",
                    "2099-01-01",
                    "fake",
                ),
            )
        db.execute(
            "INSERT INTO projects VALUES ('own','Own project','own','active','2026-11-05','openai')"
        )
        db.execute(
            "INSERT INTO messages(role,text,created_at,provider) VALUES ('user','Own message','2026-11-05','openai')"
        )
        db.execute("INSERT INTO engagements VALUES ('own topic','openai',1,'2026-11-05')")
        db.execute("INSERT INTO engagements VALUES ('fake topic','fake',9999,'2099-01-01')")
        store.set(db, "life_state", {"provider": "fake", "signals": {"energy": 0.1}})
        store.set(db, "current_activity", "Simulated work")
    state = store.state("openai")
    assert state["life_state"] == {}
    assert state["current_activity"] == "Original title"
    assert [p["id"] for p in state["projects"]] == ["own"]
    assert [m["text"] for m in state["messages"]] == ["Own message"]
    assert [i["topic"] for i in state["interests"]] == ["own topic"]
    assert own_id in [e["id"] for e in state["events"]]
    assert all(e["provider"] in {"openai", "system"} for e in state["events"])
    assert store.state("new-provider")["current_activity"] == "Ожидание первого шага"
    assert store.state()["life_state"]["provider"] == "fake"


def make_real_v2(directory: Path):
    directory.mkdir()
    path = directory / "life.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE events(id INTEGER PRIMARY KEY,created_at TEXT NOT NULL,kind TEXT NOT NULL,
              title TEXT NOT NULL,detail TEXT NOT NULL,operation_id TEXT NOT NULL UNIQUE,
              provider TEXT NOT NULL DEFAULT 'fake',metadata TEXT NOT NULL DEFAULT '{}');
            CREATE VIRTUAL TABLE event_search USING fts5(title,detail);
            CREATE TABLE projects(id TEXT PRIMARY KEY,title TEXT NOT NULL,content TEXT NOT NULL,
              status TEXT NOT NULL,updated_at TEXT NOT NULL,provider TEXT NOT NULL DEFAULT 'fake');
            CREATE TABLE messages(id INTEGER PRIMARY KEY,role TEXT NOT NULL,text TEXT NOT NULL,
              created_at TEXT NOT NULL,provider TEXT NOT NULL DEFAULT 'fake');
            PRAGMA user_version=2;
        """)
        for key, value in {
            "character": {"id": "old-id", "name": "Old"},
            "paused": True,
            "step": 1,
            "current_activity": "Old work",
        }.items():
            db.execute("INSERT INTO meta VALUES (?,?)", (key, json.dumps(value)))
        db.execute(
            "INSERT INTO events VALUES (1,?,?,?,?,?,?,?)",
            (
                "2026-10-01T00:00:00+00:00",
                "write",
                "Old work",
                "v2 source",
                "original-op",
                "openai",
                "{}",
            ),
        )
        db.execute("INSERT INTO event_search(rowid,title,detail) VALUES (1,'Old work','v2 source')")
        db.execute(
            "INSERT INTO projects VALUES ('old','Old work','v2 artifact','active','2026-10-01','openai')"
        )
    return path


def test_real_v2_migration_and_backup_restore_preserve_sources_and_identity(tmp_path):
    original_path = make_real_v2(tmp_path / "original")
    copy_database(original_path, tmp_path / "v2-backup.sqlite3")
    store = Store(original_path.parent)
    assert store.state()["character"]["id"] == "old-id"
    assert store.project_by_id("old", "openai")["content"] == "v2 artifact"
    assert store.search("source", "openai")[0]["operation_id"] == "original-op"
    digest = store.consolidate("openai")
    assert digest["source_event_ids"] == [1]
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 8
    copy_database(store.path, tmp_path / "restored" / "life.sqlite3")
    restored = Store(tmp_path / "restored")
    assert restored.summaries("openai") == store.summaries("openai")
    assert restored.event_by_id(1) == store.event_by_id(1)
    copy_database(tmp_path / "v2-backup.sqlite3", tmp_path / "restored-v2" / "life.sqlite3")
    assert Store(tmp_path / "restored-v2").event_by_id(1) == store.event_by_id(1)


def test_future_schema_rejected_without_new_tables(tmp_path):
    with sqlite3.connect(tmp_path / "life.sqlite3") as db:
        db.execute("PRAGMA user_version=999")
    with pytest.raises(ValueError, match="newer"):
        Store(tmp_path)
    with sqlite3.connect(tmp_path / "life.sqlite3") as db:
        assert (
            db.execute("SELECT count(*) FROM sqlite_master WHERE type='table'").fetchone()[0] == 0
        )
        assert db.execute("PRAGMA user_version").fetchone()[0] == 999


def test_failed_migration_rolls_back_all_schema_changes(tmp_path):
    with sqlite3.connect(tmp_path / "life.sqlite3") as db:
        db.execute("CREATE TABLE events(id INTEGER PRIMARY KEY,provider TEXT,metadata TEXT)")
        db.execute("PRAGMA user_version=2")
    with pytest.raises(sqlite3.OperationalError):
        Store(tmp_path)
    with sqlite3.connect(tmp_path / "life.sqlite3") as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
            ("events",)
        ]
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
