import json
import sqlite3

import pytest

from app.backup import copy_database
from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.export import records
from app.storage import Store


class Scripted(FakeModelProvider):
    def __init__(self, name, decision):
        self.name = name
        self.decision = decision

    def decide(self, context):
        return self.decision


def write(name, text, project="own"):
    return Scripted(
        name,
        Decision(kind="write", reason="Continue the existing work", project_id=project, text=text),
    )


def test_legacy_migration_is_explicit_and_preserves_originals(tmp_path):
    old = Store(tmp_path)
    identity = old.state()["character"]
    assert Engine(old, write("openai", "Original artifact")).step()
    assert Engine(old, write("fake", "Simulation", "fixture")).step()
    original = old.project_by_id("own")
    old.consolidate("openai")
    source = old.add_source("openai", "Original source", "Evidence", allow_cloud=True)
    with old.transaction() as db:
        db.execute("DROP TABLE world_records")
        db.execute("PRAGMA user_version=4")
    detached = Store(tmp_path, world_id="live")
    assert detached.state("openai")["projects"] == []
    adopted = Store(tmp_path, world_id="live", legacy_provider="openai")
    assert adopted.state("ollama")["character"] == identity
    assert any(row["kind"] == "birth" for row in adopted.history("ollama"))
    assert adopted.project_by_id("own", "ollama") == original
    assert adopted.project_by_id("fixture", "openai") is None
    assert adopted.source_by_id(source["id"], "ollama")["text"] == "Evidence"
    # Existing summaries survive adoption without buying a duplicate version.
    assert len(adopted.summaries("ollama")) == 1
    adopted.consolidate("openai")
    with pytest.raises(ValueError, match="already bound"):
        Store(tmp_path, world_id="other", legacy_provider="openai")
    with sqlite3.connect(adopted.path) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("PRAGMA user_version").fetchone()[0] == 8


def test_same_world_survives_adapter_swaps_without_schema_changes(tmp_path):
    identity = None
    source_id = None
    for index, name in enumerate(("openai", "fake", "ollama", "openai")):
        store = Store(tmp_path, world_id="resident")
        engine = Engine(store, write(name, f"Section {index}"))
        if identity is None:
            identity = engine.context()["character"]
            source_id = store.add_source(name, "Reference", "Original reference", allow_cloud=True)[
                "id"
            ]
        assert engine.context()["character"] == identity
        assert store.source_by_id(source_id, name)["text"] == "Original reference"
        assert engine.step()
        assert engine.context()["step"] == index + 1
        assert store.project_by_id("own", name)["content"] == "\n\n".join(
            f"Section {i}" for i in range(index + 1)
        )
        assert len(store.search("Section", name)) == index + 1
        digest = store.consolidate(name)
        assert digest is not None
        assert digest["version"] == index + 1
        assert len(store.summaries(name, latest_only=True)) == 1
        assert store.state(name)["life_state"]["signals"]["energy"] < 0.7 - index * 0.02
        engine.chat(f"Message {index}")
        assert len(store.state(name)["messages"]) == 2 * (index + 1)
        with store.transaction() as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 8
    assert {row["provider"] for row in store.history("openai") if row["kind"] == "write"} == {
        "openai",
        "fake",
        "ollama",
    }


def test_different_world_cannot_read_or_overwrite_existing_material(tmp_path):
    one = Store(tmp_path, world_id="one")
    assert Engine(one, write("openai", "One private artifact")).step()
    source = one.add_source(
        "openai", "Public only in one", "External text", privacy="public", allow_cloud=True
    )
    two = Store(tmp_path, world_id="two")
    Engine(one, write("openai", "Another section")).pause(True)
    assert two.state("openai")["paused"] is False
    assert two.state("openai")["life_state"] == {}
    assert two.project_by_id("own", "openai") is None
    assert two.source_by_id(source["id"], "openai") is None
    assert two.sources("openai") == []
    assert two.search("private", "openai") == []
    with pytest.raises(ValueError, match="another world's"):
        Engine(two, write("openai", "Overwrite attempt")).step()
    assert one.project_by_id("own", "openai")["content"] == "One private artifact"


def test_backup_restore_preserves_world_and_failed_adoption_is_atomic(tmp_path):
    path = tmp_path / "original"
    store = Store(path, world_id="resident")
    Engine(store, write("openai", "Durable original")).step()
    backup = tmp_path / "snapshot.sqlite3"
    copy_database(store.path, backup)
    restored_path = tmp_path / "restored" / "life.sqlite3"
    copy_database(backup, restored_path)
    restored = Store(restored_path.parent, world_id="resident")
    assert restored.state("ollama")["character"] == store.state("openai")["character"]
    assert restored.project_by_id("own", "ollama")["content"] == "Durable original"
    with restored.transaction() as db:
        restored.set(db, "world_binding:openai", "different")
        db.execute("DROP TABLE world_records")
        db.execute("PRAGMA user_version=4")
    with pytest.raises(ValueError, match="already bound"):
        Store(restored_path.parent, world_id="resident", legacy_provider="openai")
    with sqlite3.connect(restored_path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 4
        assert (
            db.execute("SELECT name FROM sqlite_master WHERE name='world_records'").fetchone()
            is None
        )
        assert (
            db.execute("SELECT content FROM projects WHERE id='own'").fetchone()[0]
            == "Durable original"
        )


def test_export_after_clone_swap_includes_original_provenance_and_scoped_state(tmp_path):
    legacy = Store(tmp_path / "original")
    Engine(legacy, write("openai", "Canonical original")).step()
    Engine(legacy, write("fake", "Legacy simulation", "fixture")).step()
    source = legacy.add_source("openai", "Source original", "Reference evidence", allow_cloud=True)
    legacy.add_source(
        "fake", "Simulation source", "Fake evidence", privacy="public", allow_cloud=True
    )
    legacy.consolidate("openai")
    Engine(legacy, write("openai", "Unused")).chat("Canonical message")
    copy_database(legacy.path, tmp_path / "clone" / "life.sqlite3")
    clone = Store(tmp_path / "clone", world_id="resident", legacy_provider="openai")
    Engine(clone, write("ollama", "Continued by another adapter")).step()
    Engine(clone, write("ollama", "Unused")).pause(True)
    exported = [json.loads(line) for line in records(clone.path, "ollama", store=clone)]
    assert exported[0]["data"]["world_id"] == "resident"
    projects = [row["data"] for row in exported if row["record_type"] == "project"]
    assert len(projects) == 1
    assert projects[0]["provider"] == "openai"
    assert projects[0]["content"] == "Canonical original\n\nContinued by another adapter"
    events = [row["data"] for row in exported if row["record_type"] == "event"]
    assert {row["provider"] for row in events if row["kind"] == "write"} == {"openai", "ollama"}
    assert all(row["provider"] != "fake" for row in events)
    sources = [row["data"] for row in exported if row["record_type"] == "library_source"]
    assert [row["id"] for row in sources] == [source["id"]]
    assert sources[0]["provider"] == "openai"
    messages = [row["data"] for row in exported if row["record_type"] == "message"]
    assert messages[0]["text"] == "Canonical message"
    assert any(
        row["record_type"] == "summary" and row["data"]["provider"] == "openai" for row in exported
    )
    states = {
        row["data"]["key"]: row["data"]["value"]
        for row in exported
        if row["record_type"] == "state"
    }
    assert states["paused"] is True
    assert states["life_state"]["provider"] == "resident"
    assert "world:resident:" not in json.dumps(exported)


def test_repeated_adoption_does_not_import_later_legacy_history_or_controls(tmp_path):
    legacy = Store(tmp_path)
    Engine(legacy, write("openai", "Initial original")).step()
    resident = Store(tmp_path, world_id="resident", legacy_provider="openai")
    Engine(resident, write("openai", "Unused")).pause(True)
    # Simulate a stale pre-migration process or an explicit legacy fixture writer.
    Engine(legacy, write("fake", "Later fake fixture", "fake-later")).step()
    Engine(legacy, write("openai", "Later unadopted history", "openai-later")).step()
    legacy.add_source("openai", "Later legacy source", "Unadopted reference", allow_cloud=True)
    restarted = Store(tmp_path, world_id="resident", legacy_provider="openai")
    assert restarted.project_by_id("own", "ollama")["content"] == "Initial original"
    assert restarted.project_by_id("fake-later", "ollama") is None
    assert restarted.project_by_id("openai-later", "ollama") is None
    assert restarted.sources("ollama") == []
    assert restarted.state("ollama")["paused"] is True
