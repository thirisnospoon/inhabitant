import json
import sqlite3
import threading

import pytest
from pydantic import ValidationError

from app.backup import copy_database
from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.knowledge import KnowledgeInput, KnowledgeStore, SourceRef, VersionConflict
from app.storage import Store


class Scripted(FakeModelProvider):
    name = "openai"

    def __init__(self, decision):
        self.decision = decision

    def decide(self, context):
        return self.decision


def material(store, *, private=False):
    return store.add_source(
        "openai",
        "Private source" if private else "Reference",
        "An unchanged source original",
        privacy="private" if private else "public",
        allow_cloud=not private,
    )


def payload(
    source,
    *,
    title="A revisable claim",
    body="An assertion grounded in the saved material",
    consent=True,
):
    return KnowledgeInput(
        title=title,
        body=body,
        source_refs=[SourceRef(kind="source", id=source["id"])],
        privacy="public",
        allow_cloud=consent,
    )


def remember(value, reason="Choose to retain an assertion"):
    return Decision(kind="remember_knowledge", reason=reason, text=value.model_dump_json())


def test_remember_and_revise_are_atomic_sourced_versions_with_generic_events(tmp_path):
    store = Store(tmp_path, world_id="resident")
    source = material(store)
    engine = Engine(store, Scripted(remember(payload(source))))
    assert engine.step()
    repo = KnowledgeStore(store, "ollama")
    recorded = repo.retrieve()[0]
    original = repo.get(recorded["knowledge_id"])
    first_result = next(
        row for row in store.history("ollama") if row["kind"] == "remember_knowledge"
    )
    assert first_result["operation_id"] == original["operation_id"]
    assert json.loads(first_result["metadata"])["verified"] is False
    assert engine.context()["step"] == 1
    assert store.state("openai")["life_state"]["source_kind"] == "remember_knowledge"
    revised = payload(source, body="A narrower, corrected assertion")
    correction = Decision(
        kind="revise_knowledge",
        reason="Reconsider",
        text=revised.model_dump_json(),
        knowledge_id=recorded["knowledge_id"],
        knowledge_version=1,
        correction_reason="The first interpretation was too broad",
    )
    assert Engine(store, Scripted(correction)).step()
    assert repo.get(recorded["knowledge_id"])["version"] == 2
    assert repo.get(recorded["knowledge_id"], version=1)["body"] == original["body"]
    assert store.source_by_id(source["id"], "openai")["text"] == "An unchanged source original"
    with pytest.raises(VersionConflict):
        Engine(store, Scripted(correction)).step()
    assert len(repo.history(recorded["knowledge_id"])) == 2


def test_private_knowledge_title_body_and_reason_never_enter_events_or_context(tmp_path):
    store = Store(tmp_path, world_id="resident")
    source = material(store, private=True)
    secret_title, secret_body = "Local-only unique title", "Local-only unique sensitive assertion"
    engine = Engine(
        store,
        Scripted(
            remember(payload(source, title=secret_title, body=secret_body), reason=secret_body)
        ),
    )
    assert engine.step()
    repo = KnowledgeStore(store, "openai")
    private = repo.retrieve(for_model=False)[0]
    assert repo.get(private["knowledge_id"])["body"] == secret_body
    assert repo.retrieve() == []
    for rendered in (
        json.dumps(engine.context()),
        json.dumps(store.state("openai")),
        json.dumps(store.search("Local-only", "openai")),
    ):
        assert secret_title not in rendered
        assert secret_body not in rendered
    with pytest.raises(ValueError, match="cloud consent"):
        Engine(
            store,
            Scripted(
                Decision(
                    kind="read_knowledge", reason=secret_body, knowledge_id=private["knowledge_id"]
                )
            ),
        ).step()
    assert not any(row["kind"] == "read_knowledge" for row in store.history("openai"))


def test_read_knowledge_provides_exact_bounded_version_excerpt_and_provenance(tmp_path):
    store = Store(tmp_path, world_id="resident")
    repo = KnowledgeStore(store, "openai")
    body = "界" * 4000
    saved = repo.create(payload(material(store), body=body))
    read = Decision(
        kind="read_knowledge",
        reason="Inspect the saved original",
        knowledge_id=saved["knowledge_id"],
        knowledge_version=1,
        source_offset=300,
        source_limit=2000,
    )
    engine = Engine(store, Scripted(read))
    assert engine.step()
    event = next(row for row in store.history("openai") if row["kind"] == "read_knowledge")
    metadata = json.loads(event["metadata"])
    assert metadata["offset"] == 300
    assert metadata["length"] == 200
    context = engine.context()
    excerpt = context["knowledge"][0]
    assert excerpt["view"] == "read_excerpt"
    assert excerpt["body"] == body[300:500]
    assert excerpt["source_event_id"] == event["id"]
    assert excerpt["version"] == 1
    assert excerpt["verified"] is False
    assert "界" not in event["detail"]
    assert (
        len(json.dumps(context["knowledge"], ensure_ascii=False, separators=(",", ":")).encode())
        <= 2000
    )
    assert len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode()) <= 12000


def test_reading_an_old_corrected_version_discloses_that_it_is_superseded(tmp_path):
    store = Store(tmp_path, world_id="resident")
    repo = KnowledgeStore(store, "openai")
    source = material(store)
    first = repo.create(payload(source, body="Earlier assertion"))
    repo.update(
        first["knowledge_id"],
        payload(source, body="Corrected assertion"),
        expected_version=1,
        correction_reason="Reconsider",
    )
    engine = Engine(
        store,
        Scripted(
            Decision(
                kind="read_knowledge",
                reason="Compare the original",
                knowledge_id=first["knowledge_id"],
                knowledge_version=1,
            )
        ),
    )
    assert engine.step()
    excerpt = engine.context()["knowledge"][0]
    assert excerpt["body"] == "Earlier assertion"
    assert excerpt["is_current"] is False
    assert excerpt["current_version"] == 2


def test_pause_epoch_discards_inflight_knowledge_without_writing_a_version(tmp_path):
    store = Store(tmp_path)
    source = material(store)
    started, release = threading.Event(), threading.Event()

    class Slow(Scripted):
        def decide(self, context):
            started.set()
            assert release.wait(5)
            return self.decision

    engine = Engine(store, Slow(remember(payload(source))))
    results = []
    thread = threading.Thread(target=lambda: results.append(engine.step()))
    thread.start()
    assert started.wait(2)
    engine.pause(True)
    engine.pause(False)
    release.set()
    thread.join(3)
    assert results == [False]
    with store.transaction() as db:
        assert db.execute("SELECT count(*) FROM knowledge_versions").fetchone()[0] == 0


def test_result_failure_rolls_back_knowledge_and_intention_together(tmp_path, monkeypatch):
    store = Store(tmp_path)
    source = material(store)
    real_event = store.event

    def failed_result(db, kind, *args, **kwargs):
        if kind == "remember_knowledge":
            raise RuntimeError("Simulated result journal failure")
        return real_event(db, kind, *args, **kwargs)

    monkeypatch.setattr(store, "event", failed_result)
    with pytest.raises(RuntimeError, match="journal failure"):
        Engine(store, Scripted(remember(payload(source)))).step()
    with store.transaction() as db:
        assert db.execute("SELECT count(*) FROM knowledge_records").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM knowledge_versions").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM events WHERE kind='intention'").fetchone()[0] == 0
    assert store.state("openai")["paused"] is True


@pytest.mark.parametrize("text", ["not JSON", "{}", '{"title":"No evidence","body":"Not sourced"}'])
def test_invalid_knowledge_json_cannot_create_a_result(tmp_path, text):
    store = Store(tmp_path)
    with pytest.raises(ValidationError):
        Engine(store, Scripted(Decision(kind="remember_knowledge", reason="Try", text=text))).step()
    assert not any(row["kind"] == "remember_knowledge" for row in store.history("openai"))
    with store.transaction() as db:
        assert db.execute("SELECT count(*) FROM knowledge_records").fetchone()[0] == 0


def test_schema6_backup_migration_preserves_original_world_and_rolls_back_fault(
    tmp_path, monkeypatch
):
    from app import storage

    original = Store(tmp_path / "old", world_id="resident")
    source = material(original)
    identity = original.state()["character"]
    with original.transaction() as db:
        db.execute("DROP TABLE knowledge_versions")
        db.execute("DROP TABLE knowledge_records")
        db.execute("PRAGMA user_version=6")
        old_events = [tuple(row) for row in db.execute("SELECT * FROM events ORDER BY id")]
    copy_database(original.path, tmp_path / "pre-v7.sqlite3")
    migrated = Store(original.path.parent, world_id="resident")
    assert migrated.state()["character"] == identity
    assert migrated.source_by_id(source["id"], "ollama")["text"] == source["text"]
    with migrated.transaction() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 8
        assert [tuple(row) for row in db.execute("SELECT * FROM events ORDER BY id")] == old_events
    copy_database(tmp_path / "pre-v7.sqlite3", tmp_path / "failed" / "life.sqlite3")
    real_migration = storage.migrate_knowledge

    def interrupted(db):
        real_migration(db)
        raise RuntimeError("Simulated schema7 interruption")

    monkeypatch.setattr(storage, "migrate_knowledge", interrupted)
    with pytest.raises(RuntimeError, match="schema7 interruption"):
        Store(tmp_path / "failed", world_id="resident")
    with sqlite3.connect(tmp_path / "failed" / "life.sqlite3") as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 6
        assert (
            db.execute("SELECT name FROM sqlite_master WHERE name='knowledge_records'").fetchone()
            is None
        )
        assert db.execute("SELECT value FROM meta WHERE key='character'").fetchone()[
            0
        ] == json.dumps(identity, ensure_ascii=False)


def test_knowledge_decision_contract_uses_small_json_text_not_nested_schema():
    schema = json.dumps(Decision.model_json_schema())
    assert "KnowledgeInput" not in schema
    assert len(schema.encode()) < 5000
    for fields in (
        {"kind": "remember_knowledge", "text": ""},
        {"kind": "read_knowledge", "knowledge_id": ""},
        {"kind": "read_knowledge", "knowledge_id": "id", "text": "replacement"},
        {"kind": "revise_knowledge", "knowledge_id": "id", "text": "{}", "knowledge_version": 0},
    ):
        with pytest.raises(ValidationError):
            Decision(reason="Test contract", **fields)
