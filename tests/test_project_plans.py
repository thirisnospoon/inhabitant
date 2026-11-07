import json
import sqlite3
import threading

import pytest
from pydantic import ValidationError

from app.backup import copy_database
from app.domain import Decision, FakeModelProvider
from app.engine import CONTEXT_BYTES, Engine
from app.projects import ProjectPlan
from app.storage import Store


class Scripted(FakeModelProvider):
    def __init__(self, decision, name="openai"):
        self.name = name
        self.decision = decision

    def decide(self, context):
        return self.decision


def initial_project(store, name="openai"):
    engine = Engine(
        store,
        Scripted(
            Decision(
                kind="write",
                reason="Create an original",
                project_id="project",
                project_title="Original",
                text="First original",
            ),
            name,
        ),
    )
    assert engine.step()
    return engine


def planning(**changes):
    plan = {
        "goal": "Compare the recorded observations",
        "steps": ["Read sources", "Compare differences"],
        "next_step": "Read sources",
        "open_questions": ["Which differences have evidence?"],
        **changes,
    }
    return Decision(
        kind="plan_project",
        reason="Choose a possible continuation",
        project_id="project",
        plan=ProjectPlan(**plan),
    )


def test_explicit_plan_is_intention_and_versions_preserve_originals(tmp_path):
    store = Store(tmp_path, world_id="resident")
    initial_project(store)
    assert store.project_plan("project", "openai") is None
    assert Engine(store, Scripted(planning())).step()
    passport = store.project_plan("project", "openai")
    assert passport["goal"] == "Compare the recorded observations"
    assert passport["epistemic"] == "project_intentions_not_completed_steps"
    assert passport["plan_version"] == passport["project_version"] == 2
    assert store.project_by_id("project", "openai")["content"] == "First original"
    original_source = passport["source_event_id"]
    assert store.event_by_id(original_source, "openai")["kind"] == "plan_project"
    assert Engine(store, Scripted(planning())).context()["step"] == 2
    assert store.state("openai")["current_activity"].startswith("Уточняет план:")
    assert Engine(
        store,
        Scripted(
            Decision(kind="write", reason="Continue", project_id="project", text="Second original"),
            "ollama",
        ),
    ).step()
    assert store.project_version("project", 1, "ollama")["content"] == "First original"
    version = store.project_version("project", 3, "openai")
    assert version["content"] == "First original\n\nSecond original"
    assert version["provider"] == "ollama"
    assert (
        store.event_by_id(version["source_event_id"], "openai")["operation_id"]
        == version["operation_id"]
    )
    assert store.project_plan("project", "ollama")["source_event_id"] == original_source
    assert store.project_plan("project", "ollama")["project_version"] == 3
    versions = store.project_versions("project", "openai")
    assert [row["version"] for row in versions] == [3, 2, 1]
    assert all("content" not in row for row in versions)
    assert Engine(
        store, Scripted(Decision(kind="finish", reason="Conclude", project_id="project"), "ollama")
    ).step()
    assert store.project_plan("project", "openai")["status"] == "done"
    assert store.project_version("project", 4, "openai")["change_kind"] == "finish"
    with store.transaction() as db:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute("UPDATE project_versions SET content='changed' WHERE project_id='project'")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute("DELETE FROM project_versions WHERE project_id='project'")


def test_project_pause_is_not_completion_and_requires_explicit_resume(tmp_path):
    store = Store(tmp_path)
    initial_project(store)
    assert Engine(
        store, Scripted(planning(status="paused", pause_reason="Need another original source"))
    ).step()
    assert store.project_by_id("project", "openai")["status"] == "paused"
    assert store.project_plan("project", "openai")["pause_reason"] == "Need another original source"
    with pytest.raises(ValueError, match="completed project"):
        Engine(
            store,
            Scripted(
                Decision(
                    kind="write", reason="Try", project_id="project", text="Must not be written"
                )
            ),
        ).step()
    assert len(store.project_versions("project", "openai")) == 2
    resume = Engine(store, Scripted(planning(next_step="Ask a narrower question")))
    resume.pause(False)
    assert resume.step()
    assert store.project_plan("project", "openai")["status"] == "active"
    assert store.project_by_id("project", "openai")["content"] == "First original"


@pytest.mark.parametrize(
    "fields",
    [
        {"goal": " "},
        {"goal": "x" * 1001},
        {"steps": ["x"] * 9},
        {"steps": ["x" * 301]},
        {"open_questions": ["x"] * 9},
        {"next_step": "x" * 501},
        {"status": "paused", "pause_reason": ""},
        {"status": "done"},
        {"pause_reason": "Active yet paused"},
        {"goal": "sk-" + "x" * 35},
    ],
)
def test_plan_dto_bounds_and_status_consistency(fields):
    with pytest.raises((ValidationError, ValueError)):
        ProjectPlan(**{"goal": "A real goal", **fields})


def test_unknown_cross_world_and_repeated_plan_are_rejected(tmp_path):
    store = Store(tmp_path, world_id="resident")
    with pytest.raises(ValueError, match="existing unfinished"):
        Engine(store, Scripted(planning())).step()
    with store.transaction() as db:
        assert db.execute("SELECT count(*) FROM project_versions").fetchone()[0] == 0
    Engine(store, Scripted(planning())).pause(False)
    initial_project(store)
    assert Engine(store, Scripted(planning())).step()
    with pytest.raises(ValueError, match="Repeated project plan"):
        Engine(store, Scripted(planning())).step()
    other = Store(tmp_path, world_id="another")
    assert other.project_plan("project", "openai") is None
    assert other.project_versions("project", "openai") == []
    assert other.project_version("project", 1, "openai") is None


def test_stale_model_plan_cannot_commit_after_pause_resume(tmp_path):
    store = Store(tmp_path)
    initial_project(store)
    started, release = threading.Event(), threading.Event()

    class Slow(Scripted):
        def decide(self, context):
            started.set()
            assert release.wait(5)
            return self.decision

    engine = Engine(store, Slow(planning()))
    results = []
    thread = threading.Thread(target=lambda: results.append(engine.step()))
    thread.start()
    assert started.wait(2)
    engine.pause(True)
    engine.pause(False)
    release.set()
    thread.join(3)
    assert results == [False]
    assert store.project_plan("project", "openai") is None
    assert len(store.project_versions("project", "openai")) == 1


def test_v5_migration_backup_restore_does_not_guess_a_goal(tmp_path):
    original = Store(tmp_path / "old")
    initial_project(original)
    identity = original.state()["character"]
    with original.transaction() as db:
        db.execute("DROP TABLE project_versions")
        db.execute("PRAGMA user_version=5")
    backup = tmp_path / "v5.sqlite3"
    copy_database(original.path, backup)
    migrated = Store(original.path.parent, world_id="resident", legacy_provider="openai")
    assert migrated.state("ollama")["character"] == identity
    assert migrated.project_plan("project", "ollama") is None
    version = migrated.project_version("project", 1, "ollama")
    assert version["content"] == "First original"
    assert version["plan"] is None
    assert version["change_kind"] == "migration"
    assert version["provenance"].startswith("legacy_current_state_snapshot")
    copy_database(backup, tmp_path / "restored" / "life.sqlite3")
    restored = Store(tmp_path / "restored", world_id="resident", legacy_provider="openai")
    assert restored.project_version("project", 1, "openai")["content"] == version["content"]
    assert restored.project_plan("project", "openai") is None


def test_context_passport_stays_bounded_and_does_not_send_old_version_content(tmp_path):
    store = Store(tmp_path)
    engine = initial_project(store)
    plan = planning(
        goal="界" * 1000,
        steps=["界" * 300] * 8,
        next_step="界" * 500,
        open_questions=["界" * 300] * 8,
    )
    assert Engine(store, Scripted(plan)).step()
    context = engine.context()
    assert (
        len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        <= CONTEXT_BYTES
    )
    assert context["projects"][0]["passport"]["goal"]
    assert "content" not in context["projects"][0]["passport"]
    assert "project_versions" not in context


def test_failed_v6_snapshot_migration_is_atomic(tmp_path, monkeypatch):
    from app import projects

    store = Store(tmp_path)
    initial_project(store)
    original = store.project_by_id("project", "openai")
    with store.transaction() as db:
        db.execute("DROP TABLE project_versions")
        db.execute("PRAGMA user_version=5")

    def interrupted(*args, **kwargs):
        raise RuntimeError("Simulated interrupted snapshot migration")

    monkeypatch.setattr(projects, "snapshot", interrupted)
    with pytest.raises(RuntimeError, match="interrupted snapshot"):
        Store(tmp_path)
    with sqlite3.connect(store.path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 5
        assert (
            db.execute("SELECT name FROM sqlite_master WHERE name='project_versions'").fetchone()
            is None
        )
        assert (
            db.execute("SELECT content FROM projects WHERE id='project'").fetchone()[0]
            == original["content"]
        )
