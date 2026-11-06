from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.backup import copy_database
from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.main import create_app
from app.storage import Store


def test_pause_persistence_and_resume(tmp_path: Path):
    engine = Engine(Store(tmp_path), FakeModelProvider())
    identity = engine.store.state()["character"]
    assert engine.step()
    engine.pause(True)
    events = engine.store.state()["events"]
    assert not engine.step()
    restarted = Engine(Store(tmp_path), FakeModelProvider())
    assert restarted.store.state()["character"] == identity
    assert restarted.store.state()["events"] == events
    assert not restarted.step()
    restarted.pause(False)
    assert restarted.step()
    assert restarted.store.state()["projects"][0]["content"]


def test_retrieval_and_provenance(tmp_path: Path):
    engine = Engine(Store(tmp_path), FakeModelProvider())
    engine.step()
    results = engine.store.search("запись")
    assert results
    assert all(row["id"] and row["operation_id"] for row in results)
    assert engine.store.search('" OR *') == []


def test_invalid_decision_does_not_mutate_world(tmp_path: Path):
    class Broken(FakeModelProvider):
        def decide(self, context):
            return Decision(kind="shell", reason="bad")

    engine = Engine(Store(tmp_path), Broken())
    before = engine.store.state()
    with pytest.raises(ValidationError):
        engine.step()
    after = engine.store.state()
    assert after["projects"] == before["projects"]
    assert [e for e in after["events"] if e["kind"] != "error"] == before["events"]
    assert after["events"][0]["kind"] == "error"
    assert after["last_error"]


def test_api(tmp_path: Path):
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/state").json()["mode"] == "simulation"
        assert client.post("/api/chat", json={"text": "Привет"}).status_code == 200
        assert len(client.get("/api/state").json()["messages"]) == 2
        assert client.post("/api/control", json={"paused": True}).status_code == 200
        assert not client.post("/api/step").json()["executed"]
        assert client.post("/api/control", json={"paused": "false"}).status_code == 422
        assert client.post("/api/chat", json={"text": " "}).status_code == 422


def test_backup_restore(tmp_path: Path):
    source = Store(tmp_path / "source")
    engine = Engine(source, FakeModelProvider())
    engine.step()
    copy_database(source.path, tmp_path / "backup.sqlite3")
    copy_database(tmp_path / "backup.sqlite3", tmp_path / "restored" / "life.sqlite3")
    restored = Store(tmp_path / "restored")
    assert source.state() == restored.state()
    with pytest.raises(ValueError):
        copy_database(source.path, restored.path)
