import json
import sqlite3
import threading
from pathlib import Path

import pytest

from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.storage import Store


class Controlled(FakeModelProvider):
    name = "controlled"

    def __init__(self, decision):
        self.decision = decision

    def decide(self, context):
        return self.decision


def test_pause_interrupts_inflight_and_prevents_commit(tmp_path: Path):
    entered, release = threading.Event(), threading.Event()

    class Slow(FakeModelProvider):
        def decide(self, context):
            entered.set()
            assert release.wait(5)
            return super().decide(context)

    engine = Engine(Store(tmp_path), Slow())
    results = []
    worker = threading.Thread(target=lambda: results.append(engine.step()))
    worker.start()
    assert entered.wait(2)
    engine.pause(True)
    assert engine.store.state()["paused"]
    engine.pause(False)
    assert not engine.step()  # Concurrent provider invocation is rejected.
    release.set()
    worker.join(3)
    assert results == [False]
    assert not engine.store.state()["projects"]


def test_rest_persists_and_prevents_paid_step(tmp_path: Path):
    provider = Controlled(Decision(kind="rest", reason="rest", rest_seconds=300))
    engine = Engine(Store(tmp_path), provider)
    assert engine.step()
    assert engine.store.state()["wake_at"]
    restored = Engine(Store(tmp_path), provider)
    assert not restored.step()


def test_multiple_projects_engagement_and_provider_isolation(tmp_path: Path):
    store = Store(tmp_path)
    fake = Engine(store, FakeModelProvider())
    fake.step()
    provider = Controlled(
        Decision(kind="write", reason="a", text="one", project_id="a", topic="geometry")
    )
    engine = Engine(store, provider)
    assert not engine.context()["projects"]
    assert all(e["provider"] != "fake" for e in engine.context()["events"])
    assert engine.step()
    provider.decision = Decision(
        kind="write", reason="b", text="two", project_id="b", topic="geometry"
    )
    assert engine.step()
    assert len(engine.context()["projects"]) == 2
    assert engine.context()["interests"][0]["count"] == 2
    assert engine.context()["interests"][0]["basis"] == "observed_engagement"


def test_reflection_is_hypothesis_with_sources_and_real_read(tmp_path: Path):
    provider = Controlled(
        Decision(kind="write", reason="a", text="geometry source", project_id="a")
    )
    engine = Engine(Store(tmp_path), provider)
    engine.step()
    provider.decision = Decision(
        kind="read", reason="read", project_id="a", memory_query="geometry"
    )
    engine.step()
    provider.decision = Decision(
        kind="reflect",
        reason="reflect",
        text="Maybe geometry interests me",
        memory_query="geometry",
    )
    engine.step()
    state = engine.store.state()
    event = state["events"][0]
    assert '"epistemic": "hypothesis"' in event["metadata"]
    assert '"source_event_ids": [' in event["metadata"]
    assert not state["interests"]


def test_invalid_read_has_no_success_or_project_mutations(tmp_path: Path):
    engine = Engine(
        Store(tmp_path), Controlled(Decision(kind="read", reason="bad", project_id="missing"))
    )
    before = engine.store.state()
    with pytest.raises(ValueError):
        engine.step()
    after = engine.store.state()
    assert [e for e in after["events"] if e["kind"] != "error"] == before["events"]
    assert after["events"][0]["kind"] == "error"
    assert after["projects"] == []
    assert after["last_error"]["code"] == "step_failed"


def test_legacy_schema_upgrade_preserves_data(tmp_path: Path):
    store = Store(tmp_path)
    engine = Engine(store, FakeModelProvider())
    engine.step()
    identity = store.state()["character"]
    projects = store.state()["projects"]
    with sqlite3.connect(store.path) as db:
        db.execute("DROP TABLE creative_artifacts")
        db.execute("ALTER TABLE events DROP COLUMN provider")
        db.execute("ALTER TABLE events DROP COLUMN metadata")
        db.execute("ALTER TABLE projects DROP COLUMN provider")
        db.execute("ALTER TABLE messages DROP COLUMN provider")
        db.execute("DROP TABLE engagements")
        db.execute("PRAGMA user_version=1")
    migrated = Store(tmp_path)
    assert migrated.state()["character"] == identity
    assert migrated.state()["projects"] == projects
    assert migrated.search("запись")


def test_large_unicode_history_has_bounded_context_with_evidence(tmp_path: Path):
    store = Store(tmp_path)
    huge = "История宇宙🌍" * 2000
    with store.transaction() as db:
        for i in range(30):
            store.event(db, "write", f"Проект {i}", huge, provider="controlled")
            db.execute(
                "INSERT INTO messages(role,text,created_at,provider) VALUES (?,?,?,?)",
                ("user", huge, "2026-11-05T00:00:00+00:00", "controlled"),
            )
            db.execute(
                "INSERT INTO projects(id,title,content,status,updated_at,provider) VALUES (?,?,?,?,?,?)",
                (
                    str(i),
                    f"Проект {i}",
                    huge,
                    "active",
                    f"2026-11-05T00:00:{i:02d}+00:00",
                    "controlled",
                ),
            )
    context = store.context("controlled", "История")
    assert len(json.dumps(context, ensure_ascii=False).encode("utf-8")) < 15000
    assert context["context_truncated"]
    assert context["projects"][0]["id"] == "29"
    assert context["events"][0]["id"]
    assert context["projects"][0]["excerpt_truncated"]
    assert context["messages"][-1]["text"]


def test_provider_failure_pauses_durably_until_explicit_resume(tmp_path: Path):
    class Failing(FakeModelProvider):
        calls = 0

        def decide(self, context):
            self.calls += 1
            raise RuntimeError("provider failed")

    provider = Failing()
    engine = Engine(Store(tmp_path), provider)
    before = engine.store.state()["events"]
    with pytest.raises(RuntimeError):
        engine.step()
    assert provider.calls == 1
    assert engine.store.state()["paused"]
    assert [e for e in engine.store.state()["events"] if e["kind"] != "error"] == before
    assert engine.store.state()["events"][0]["kind"] == "error"
    assert not engine.step()
    restarted = Engine(Store(tmp_path), provider)
    assert not restarted.step()
    assert provider.calls == 1
    restarted.pause(False)
    with pytest.raises(RuntimeError):
        restarted.step()
    assert provider.calls == 2
