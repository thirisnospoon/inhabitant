import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from app.knowledge import (
    KnowledgeError,
    KnowledgeInput,
    KnowledgeStore,
    SourceRef,
    VersionConflict,
    migrate,
)
from app.storage import Store


@pytest.fixture
def world(tmp_path):
    store = Store(tmp_path, world_id="resident")
    with store.transaction() as db:
        migrate(db)
    return store


def event(store, *, kind="write", provider="openai", metadata=None, text="Source original"):
    with store.transaction() as db:
        store.event(db, kind, "Original", text, provider=provider, metadata=metadata or {})
        return str(db.execute("SELECT max(id) FROM events").fetchone()[0])


def value(ref, **changes):
    return KnowledgeInput(
        title="A sourced assertion",
        body="This is a revisable assertion.",
        source_refs=[ref],
        **changes,
    )


def event_ref(identifier):
    return SourceRef(kind="event", id=identifier)


def source_ref(source):
    return SourceRef(kind="source", id=source["id"])


def test_create_correct_retract_and_originals_survive_provider_swap(world):
    original_id = event(world)
    repo = KnowledgeStore(world, "openai")
    first = repo.create(value(event_ref(original_id), allow_cloud=True))
    assert first["version"] == 1
    assert first["verified"] is False
    assert first["epistemic"] == "unverified_claim"
    assert first["privacy"] == "private"
    assert first["allow_cloud"] is True  # pre-existing explicit user OpenAI consent
    swap = KnowledgeStore(world, "ollama")
    corrected = swap.update(
        first["knowledge_id"],
        value(event_ref(original_id), confidence=0.9, status="contested", allow_cloud=True),
        expected_version=1,
        correction_reason="The original interpretation was too broad",
    )
    assert corrected["version"] == 2
    assert corrected["previous_version"] == corrected["corrects_version"] == 1
    assert corrected["provider"] == "ollama"
    assert corrected["world_id"] == "resident"
    assert corrected["verified"] is False
    old = repo.get(first["knowledge_id"], version=1)
    assert old["body"] == first["body"]
    assert old["confidence"] == 0.5
    assert old["provider"] == "openai"
    assert old["is_current"] is False
    assert old["superseded_by_version"] == 2
    assert len(repo.history(first["knowledge_id"])) == 2
    withdrawn = swap.update(
        first["knowledge_id"],
        value(event_ref(original_id), status="retracted", allow_cloud=True),
        expected_version=2,
        corrects_version=1,
        correction_reason="Withdraw the original claim",
    )
    assert withdrawn["corrects_version"] == 1
    assert withdrawn["status"] == "retracted"
    assert repo.retrieve() == []
    assert len(repo.history(first["knowledge_id"])) == 3
    with world.transaction() as db:
        assert (
            db.execute("SELECT detail FROM events WHERE id=?", (int(original_id),)).fetchone()[0]
            == "Source original"
        )
        for table in ("knowledge_records", "knowledge_versions"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(f"DELETE FROM {table}")
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                db.execute(f"UPDATE {table} SET id=id")


@pytest.mark.parametrize(
    "privacy,consent", [("private", False), ("private", True), ("public", False), ("public", True)]
)
def test_derived_privacy_never_exceeds_source(world, privacy, consent):
    source = world.add_source(
        "openai", "Source", "Original source", privacy=privacy, allow_cloud=consent
    )
    repo = KnowledgeStore(world, "openai")
    created = repo.create(value(source_ref(source), privacy="public", allow_cloud=True))
    assert created["privacy"] == privacy
    assert created["allow_cloud"] == consent
    assert created["source_assessment"]["qualifiers"] == ["external_source_unverified"]
    assert (repo.get(created["knowledge_id"], for_model=True) is not None) == consent
    assert bool(repo.retrieve()) == consent
    assert world.source_by_id(source["id"], "openai")["text"] == "Original source"


def test_correction_cannot_declassify_private_derivation(world):
    secret = world.add_source("openai", "Private original", "Must remain local", allow_cloud=False)
    public = world.add_source(
        "openai", "Public original", "Public text", privacy="public", allow_cloud=True
    )
    repo = KnowledgeStore(world, "openai")
    first = repo.create(value(source_ref(secret), privacy="public", allow_cloud=True))
    second = repo.update(
        first["knowledge_id"],
        value(source_ref(public), privacy="public", allow_cloud=True),
        expected_version=1,
        correction_reason="A new public source exists",
    )
    assert second["privacy"] == "private"
    assert second["allow_cloud"] is False
    assert repo.retrieve() == []
    assert repo.get(first["knowledge_id"], for_model=True) is None
    assert len(repo.history(first["knowledge_id"])) == 2


def test_transitive_source_event_chain_inherits_private_consent(world):
    source = world.add_source("openai", "Local document", "Private original", allow_cloud=False)
    read = event(
        world,
        kind="read_source",
        metadata={"source_id": source["id"], "source_import_event_id": source["source_event_id"]},
    )
    interpretation = event(world, kind="reflect", metadata={"source_event_ids": [int(read)]})
    repo = KnowledgeStore(world, "openai")
    created = repo.create(value(event_ref(interpretation), privacy="public", allow_cloud=True))
    assert created["allow_cloud"] is False
    assert created["privacy"] == "private"
    assert "external_source_unverified" in created["source_assessment"]["qualifiers"]
    assert repo.retrieve() == []


def test_knowledge_event_cannot_launder_private_knowledge_or_unknown_version(world):
    private = world.add_source("openai", "Private", "Private original", allow_cloud=False)
    repo = KnowledgeStore(world, "openai")
    first = repo.create(value(source_ref(private), allow_cloud=True))
    result_event = event(
        world,
        kind="knowledge",
        metadata={"knowledge_id": first["knowledge_id"], "knowledge_version": 1},
    )
    derived = repo.create(value(event_ref(result_event), allow_cloud=True))
    assert derived["allow_cloud"] is False
    assert "external_source_unverified" in derived["source_assessment"]["qualifiers"]
    unknown = event(world, kind="knowledge", metadata={"knowledge_id": first["knowledge_id"]})
    assert repo.create(value(event_ref(unknown), allow_cloud=True))["allow_cloud"] is False


def test_knowledge_records_are_world_scoped_and_overflowing_ids_rejected(world):
    repo = KnowledgeStore(world, "openai")
    first = repo.create(value(event_ref(event(world))))
    other = KnowledgeStore(Store(world.path.parent, world_id="other"), "openai")
    assert other.get(first["knowledge_id"]) is None
    assert other.history(first["knowledge_id"]) == []
    with pytest.raises(KnowledgeError, match="missing or belongs"):
        repo.create(value(event_ref("999999999999999999999999999999999999")))


@pytest.mark.parametrize(
    "metadata,kind,qualifier",
    [
        ({"artifact_kind": "fiction", "epistemic": "fiction"}, "write", "fiction_not_biography"),
        (
            {"artifact_kind": "design", "epistemic": "design_not_executed"},
            "write",
            "design_not_executed",
        ),
        (
            {"epistemic": "project_intentions_not_completed_steps"},
            "plan_project",
            "intention_not_completed_action",
        ),
    ],
)
def test_fiction_design_and_intentions_keep_caveats_across_corrections(
    world, metadata, kind, qualifier
):
    original = event(world, kind=kind, metadata=metadata)
    clean = world.add_source(
        "openai", "New reference", "Public original", privacy="public", allow_cloud=True
    )
    repo = KnowledgeStore(world, "openai")
    first = repo.create(value(event_ref(original), kind="procedure", allow_cloud=True))
    assert first["epistemic"] == "unexecuted_procedure"
    assert qualifier in first["source_assessment"]["qualifiers"]
    corrected = repo.update(
        first["knowledge_id"],
        value(source_ref(clean), kind="claim", confidence=1, allow_cloud=True),
        expected_version=1,
        correction_reason="Reconsider the source",
    )
    assert corrected["epistemic"] == "unverified_claim"
    assert corrected["verified"] is False
    assert qualifier in corrected["source_assessment"]["qualifiers"]


def test_project_read_tracks_fiction_and_plan_origins(world):
    with world.transaction() as db:
        db.execute(
            "INSERT INTO projects(id,title,content,status,updated_at,provider) VALUES ('story','Story','Fiction','active','2026-11-06','openai')"
        )
        world.tag(db, "projects", "story", "openai")
    event(world, kind="write", metadata={"project_id": "story", "artifact_kind": "fiction"})
    event(world, kind="plan_project", metadata={"project_id": "story"})
    read = event(world, kind="read", metadata={"project_id": "story"})
    record = KnowledgeStore(world, "openai").create(value(event_ref(read), allow_cloud=True))
    assert {"fiction_not_biography", "intention_not_completed_action"} <= set(
        record["source_assessment"]["qualifiers"]
    )


@pytest.mark.parametrize("dependency", ["unknown", "cycle", "invalid-list", "wrong-project"])
def test_unknown_or_cyclic_dependencies_fail_closed(world, dependency):
    identifier = event(world)
    metadata = {
        "unknown": {"source_event_ids": [999999]},
        "cycle": {"source_event_ids": [int(identifier)]},
        "invalid-list": {"source_event_ids": "not a list"},
        "wrong-project": {"project_id": ["not a string"]},
    }[dependency]
    with world.transaction() as db:
        db.execute(
            "UPDATE events SET kind='read',metadata=? WHERE id=?",
            (json.dumps(metadata), int(identifier)),
        )
    repo = KnowledgeStore(world, "openai")
    created = repo.create(value(event_ref(identifier), allow_cloud=True))
    assert created["allow_cloud"] is False
    assert "unresolved_or_cyclic_dependency" in created["source_assessment"]["qualifiers"]
    assert repo.retrieve() == []


def test_missing_and_foreign_sources_roll_back_new_records(world, tmp_path):
    other = Store(tmp_path, world_id="other")
    foreign_event = event(other)
    foreign_source = other.add_source(
        "openai", "Foreign", "Other world", privacy="public", allow_cloud=True
    )
    repo = KnowledgeStore(world, "openai")
    for ref in (event_ref("999999"), event_ref(foreign_event), source_ref(foreign_source)):
        with pytest.raises(KnowledgeError, match="missing or belongs"):
            repo.create(value(ref, allow_cloud=True))
    with world.transaction() as db:
        assert db.execute("SELECT count(*) FROM knowledge_records").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM knowledge_versions").fetchone()[0] == 0


def test_optimistic_concurrent_corrections_have_one_winner(world):
    repo = KnowledgeStore(world, "openai")
    ref = event_ref(event(world))
    first = repo.create(value(ref))

    def correct(index):
        try:
            return repo.update(
                first["knowledge_id"],
                value(ref),
                expected_version=1,
                correction_reason=f"Correction {index}",
            )["version"]
        except VersionConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(correct, (1, 2)))
    assert sorted(map(str, result)) == ["2", "conflict"]
    assert len(repo.history(first["knowledge_id"])) == 2


def test_bad_correction_and_duplicate_operation_leave_no_partial_rows(world):
    repo = KnowledgeStore(world, "openai")
    ref = event_ref(event(world))
    first = repo.create(value(ref), operation_id="one-operation")
    with pytest.raises(sqlite3.IntegrityError):
        repo.create(value(ref), operation_id="one-operation")
    with pytest.raises(KnowledgeError, match="corrected original"):
        repo.update(
            first["knowledge_id"],
            value(ref),
            expected_version=1,
            corrects_version=9,
            correction_reason="Missing version",
        )
    with pytest.raises(KnowledgeError, match="missing or belongs"):
        repo.update(
            first["knowledge_id"],
            value(event_ref("999999")),
            expected_version=1,
            correction_reason="Invalid evidence",
        )
    assert len(repo.history(first["knowledge_id"])) == 1
    with world.transaction() as db:
        assert db.execute("SELECT count(*) FROM knowledge_records").fetchone()[0] == 1


def test_shared_controller_transaction_rolls_back_version_and_event_together(world):
    repo = KnowledgeStore(world, "openai")
    ref = event_ref(event(world))
    with pytest.raises(RuntimeError, match="controller interruption"), world.transaction() as db:
        created = repo.create(value(ref), db=db, operation_id="shared-create")
        world.event(
            db, "knowledge", "Created claim", "An assertion was recorded", provider="openai"
        )
        raise RuntimeError("Simulated controller interruption")
    assert repo.get(created["knowledge_id"]) is None
    original = repo.create(value(ref))
    with pytest.raises(RuntimeError, match="controller interruption"), world.transaction() as db:
        repo.update(
            original["knowledge_id"],
            value(ref, confidence=0.8),
            expected_version=1,
            correction_reason="Reconsider",
            db=db,
            operation_id="shared-correction",
        )
        world.event(
            db, "knowledge", "Corrected claim", "A correction was recorded", provider="openai"
        )
        raise RuntimeError("Simulated controller interruption")
    assert len(repo.history(original["knowledge_id"])) == 1
    assert all(item["kind"] != "knowledge" for item in world.history("openai"))


def test_shared_write_failure_has_no_orphan_even_when_controller_catches_it(world):
    repo = KnowledgeStore(world, "openai")
    with world.transaction() as db:
        with pytest.raises(KnowledgeError, match="missing or belongs"):
            repo.create(value(event_ref("999999")), db=db)
        world.set(db, "controller_survived", True)
    with world.transaction() as db:
        assert db.execute("SELECT count(*) FROM knowledge_records").fetchone()[0] == 0
        assert world.get(db, "controller_survived") is True


def test_retrieval_is_bounded_literal_and_only_current(world):
    repo = KnowledgeStore(world, "openai")
    ref = event_ref(event(world))
    for index in range(10):
        repo.create(
            KnowledgeInput(
                title=f"Literal 100%_{index}",
                body="界" * 4000,
                kind="hypothesis",
                source_refs=[ref],
                allow_cloud=True,
            )
        )
    rows = repo.retrieve("100%_", limit=20, max_bytes=4000)
    assert rows
    assert len(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()) <= 4000
    assert all(row["epistemic"] == "hypothesis" and row["verified"] is False for row in rows)
    assert all(row["excerpt_truncated"] for row in rows)
    assert repo.retrieve("no-such-phrase") == []
    assert (
        KnowledgeStore(Store(world.path.parent, world_id="other"), "openai").retrieve(
            for_model=False
        )
        == []
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"confidence": -0.1},
        {"confidence": 1.1},
        {"confidence": float("nan")},
        {"status": "verified"},
        {"kind": "biographical_fact"},
        {"body": " "},
        {"body": "x" * 4001},
        {"title": "sk-" + "x" * 35},
        {"source_refs": []},
    ],
)
def test_knowledge_input_bounds_reject_unfounded_truth_status(changes):
    payload = {
        "title": "A title",
        "body": "An assertion",
        "source_refs": [{"kind": "event", "id": "1"}],
        **changes,
    }
    with pytest.raises((ValidationError, ValueError)):
        KnowledgeInput(**payload)


def test_migration_is_idempotent_atomic_and_never_changes_schema_version(tmp_path):
    store = Store(tmp_path)
    with store.transaction() as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        migrate(db)
        migrate(db)
        assert db.execute("PRAGMA user_version").fetchone()[0] == version
    other = Store(tmp_path / "failed")
    with other.transaction() as db:
        db.execute("DROP TABLE knowledge_versions")
        db.execute("DROP TABLE knowledge_records")

    class Interrupted:
        def __init__(self, db):
            self.db = db

        def execute(self, query, *args):
            if "knowledge_latest" in query:
                raise RuntimeError("Simulated migration interruption")
            return self.db.execute(query, *args)

    with pytest.raises(RuntimeError, match="migration interruption"), other.transaction() as db:
        migrate(Interrupted(db))
    with other.transaction() as db:
        assert (
            db.execute("SELECT name FROM sqlite_master WHERE name='knowledge_records'").fetchone()
            is None
        )
        assert db.execute("PRAGMA user_version").fetchone()[0] == version
