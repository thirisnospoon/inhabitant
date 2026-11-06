import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from uuid import uuid4

import pytest

from app.artifacts import ArtifactError, ArtifactQuotaExceeded, ArtifactRegistry, migrate
from app.backup import copy_database
from app.creative import MidiNote, MidiSpec, SvgRect, SvgSpec, render_midi, render_svg
from app.storage import Store

STAMP = datetime(2026, 1, 1, 23, 59, tzinfo=UTC)


def fixture(tmp_path, world="resident"):
    store = Store(tmp_path, world_id=world)
    with store.transaction() as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        migrate(db)
        assert db.in_transaction
        assert db.execute("PRAGMA user_version").fetchone()[0] == version
    return store, ArtifactRegistry(store.path, world)


def creative(kind="svg"):
    if kind == "svg":
        spec = SvgSpec(
            width=128,
            height=128,
            palette=("#123456",),
            elements=(SvgRect(kind="rect", x=10, y=10, width=64, height=32, fill=0),),
        )
        return spec, render_svg(spec)
    spec = MidiSpec(
        tempo_bpm=120, notes=(MidiNote(pitch=60, velocity=64, start_tick=0, duration_tick=480),)
    )
    return spec, render_midi(spec)


def source(
    store, result, db, *, stamp=STAMP, provider="openai", kind=None, operation=None, metadata=None
):
    operation = operation or str(uuid4()) + ":result"
    store.event(
        db,
        kind or "create_" + result.kind,
        "Created artifact",
        "Validated bytes generated; perception not recorded.",
        operation,
        provider,
        {"sha256": result.sha256} if metadata is None else metadata,
        created_at=stamp.isoformat(),
    )
    event_id = db.execute("SELECT id FROM events WHERE operation_id=?", (operation,)).fetchone()[0]
    return {
        "provider": provider,
        "source_event_id": event_id,
        "operation_id": operation,
        "created_at": stamp,
    }


def add(
    store,
    registry,
    *,
    kind="svg",
    stamp=STAMP,
    title="A generated original",
    parent_id=None,
    provider="openai",
):
    spec, result = creative(kind)
    with store.transaction() as db:
        provenance = source(store, result, db, stamp=stamp, provider=provider)
        return registry.create(title, result, spec, parent_id=parent_id, db=db, **provenance)


@pytest.mark.parametrize("kind", ["svg", "midi"])
def test_original_bytes_spec_and_source_survive_backup_without_claiming_perception(tmp_path, kind):
    store, registry = fixture(tmp_path)
    spec, result = creative(kind)
    metadata = add(store, registry, kind=kind)
    original = registry.original(metadata["id"])
    assert original["data"] == result.data
    assert original["sha256"] == result.sha256
    assert original["spec"] == json.loads(spec.model_dump_json())
    assert metadata["perception"] == "not_recorded" and metadata["quality"] == "not_assessed"
    assert metadata["epistemic"] == (
        "generated_svg_not_viewed" if kind == "svg" else "generated_midi_not_listened"
    )
    assert "data" not in registry.get(metadata["id"]) and "spec" not in registry.list()[0]
    assert "data" not in registry.specification(metadata["id"])
    destination = tmp_path / "backup.sqlite3"
    copy_database(store.path, destination)
    restored = ArtifactRegistry(destination, "resident")
    assert restored.original(metadata["id"]) == original


def test_world_ownership_is_stable_across_provider_change_and_parent_must_share_world(tmp_path):
    store, registry = fixture(tmp_path)
    first = add(store, registry)
    second = add(store, registry, parent_id=first["id"], provider="ollama", title="A later version")
    assert second["provider"] == "ollama" and second["parent_id"] == first["id"]
    other_store = Store(tmp_path, world_id="other")
    other = ArtifactRegistry(store.path, "other")
    assert other.get(first["id"]) is None
    assert other.original(first["id"]) is None
    assert other.specification(first["id"]) is None
    assert not other.list()
    with pytest.raises(ArtifactError, match="parent"):
        add(other_store, other, parent_id=first["id"])
    assert not other.list()


def test_registry_failure_or_later_failure_rolls_back_artifact_and_result_event(tmp_path):
    store, registry = fixture(tmp_path)
    with pytest.raises(RuntimeError), store.transaction() as db:
        spec, result = creative()
        provenance = source(store, result, db)
        registry.create("Original", result, spec, db=db, **provenance)
        raise RuntimeError("Crash before world transaction commit")
    assert not registry.list()
    with store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM events WHERE kind='create_svg'").fetchone()[0] == 0
    with pytest.raises(ArtifactError), store.transaction() as db:
        spec, result = creative()
        provenance = source(store, result, db)
        registry.create(
            "Original",
            result.model_copy(update={"sha256": "0" * 64}),
            spec,
            db=db,
            **provenance,
        )
    assert not registry.list()
    with store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM events WHERE kind='create_svg'").fetchone()[0] == 0


def test_savepoint_preserves_callers_prior_work_and_never_commits_outer_transaction(tmp_path):
    store, registry = fixture(tmp_path)
    connection = sqlite3.connect(store.path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        spec, result = creative()
        provenance = source(store, result, connection)
        first = registry.create("Original", result, spec, db=connection, **provenance)
        with pytest.raises(ArtifactError):
            registry.create("Conflicting title", result, spec, db=connection, **provenance)
        assert connection.in_transaction
        assert registry.get(first["id"], db=connection) is not None
        assert registry.get(first["id"]) is None
        connection.rollback()
        assert registry.get(first["id"]) is None
    finally:
        connection.close()


@pytest.mark.parametrize(
    "changes",
    [
        {"source_event_id": 999999},
        {"source_event_id": True},
        {"provider": "ollama"},
        {"operation_id": "different:result"},
    ],
)
def test_existing_matching_result_source_is_mandatory(tmp_path, changes):
    store, registry = fixture(tmp_path)
    spec, result = creative()
    with store.transaction() as db:
        provenance = source(store, result, db)
        with pytest.raises(ArtifactError):
            registry.create("Original", result, spec, db=db, **{**provenance, **changes})
    assert not registry.list()


def test_wrong_world_intention_fictional_claim_and_mismatched_source_hash_are_not_success(tmp_path):
    store, registry = fixture(tmp_path)
    spec, result = creative()
    other = ArtifactRegistry(store.path, "other")
    with store.transaction() as db:
        provenance = source(store, result, db)
        with pytest.raises(ArtifactError):
            other.create("Original", result, spec, db=db, **provenance)
        for kind, metadata in (
            ("intention", None),
            ("write", {"epistemic": "fiction"}),
            ("create_midi", None),
            ("create_svg", {"sha256": "0" * 64}),
        ):
            provenance = source(store, result, db, kind=kind, metadata=metadata)
            with pytest.raises(ArtifactError):
                registry.create("Original", result, spec, db=db, **provenance)
    assert not registry.list()


def test_tool_result_and_specification_are_revalidated_before_insert(tmp_path):
    store, registry = fixture(tmp_path)
    spec, result = creative()
    other_spec = spec.model_copy(update={"width": 256})
    with store.transaction() as db:
        provenance = source(store, result, db)
        for invalid, design in (
            (result.model_copy(update={"data": b"I wrote music"}), spec),
            (result.model_copy(update={"mime": "audio/midi"}), spec),
            (result, other_spec),
            (result, {"shell": "execute"}),
        ):
            with pytest.raises(ArtifactError):
                registry.create("Original", invalid, design, db=db, **provenance)
    assert not registry.list()


def test_retry_is_idempotent_and_cannot_rewrite_an_original_or_consume_second_slot(tmp_path):
    store, registry = fixture(tmp_path)
    spec, result = creative()
    with store.transaction() as db:
        provenance = source(store, result, db)
    first = registry.create("Original", result, spec, **provenance)
    retry = registry.create("Original", result, json.loads(spec.model_dump_json()), **provenance)
    assert retry == first
    assert len(registry.list()) == 1
    with pytest.raises(ArtifactError):
        registry.create("Different title", result, spec, **provenance)
    with pytest.raises(sqlite3.IntegrityError, match="immutable"), store.transaction() as db:
        db.execute("UPDATE creative_artifacts SET title='Changed' WHERE id=?", (first["id"],))
    with pytest.raises(sqlite3.IntegrityError, match="immutable"), store.transaction() as db:
        db.execute("DELETE FROM creative_artifacts WHERE id=?", (first["id"],))


def test_quota_is_twenty_per_world_per_utc_day_not_provider_or_local_calendar(tmp_path):
    store, registry = fixture(tmp_path)
    for number in range(20):
        add(store, registry, provider="openai" if number % 2 else "ollama")
    with pytest.raises(ArtifactQuotaExceeded):
        add(store, registry)
    # Jan 2 local +02 is still Jan 1 UTC: changing timezone cannot reset quota.
    same_utc_day = datetime(2026, 1, 2, 1, 59, tzinfo=timezone(timedelta(hours=2)))
    with pytest.raises(ArtifactQuotaExceeded):
        add(store, registry, stamp=same_utc_day)
    next_day = datetime(2026, 1, 2, tzinfo=UTC)
    assert add(store, registry, stamp=next_day)["created_at"].startswith("2026-01-02")
    other_store = Store(tmp_path, world_id="other")
    assert add(other_store, ArtifactRegistry(store.path, "other"))["world_id"] == "other"


def test_concurrent_transactions_cannot_overspend_artifact_quota_or_commit_false_success(tmp_path):
    store, registry = fixture(tmp_path)

    def attempt(number):
        try:
            add(store, registry, title=f"Original {number}")
        except ArtifactQuotaExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(attempt, range(24)))
    assert sum(results) == 20
    assert len(registry.list()) == 20
    with store.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM events WHERE kind='create_svg'").fetchone()[0] == 20


def test_migrate_is_idempotent_does_not_commit_or_reset_schema_and_rolls_back_with_caller(tmp_path):
    store = Store(tmp_path, world_id="resident")
    with store.transaction() as db:
        db.execute("DROP TABLE creative_artifacts")
        db.execute("PRAGMA user_version=7")
    with pytest.raises(RuntimeError), store.transaction() as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        migrate(db)
        migrate(db)
        assert db.execute("PRAGMA user_version").fetchone()[0] == version
        raise RuntimeError("Abort schema transaction")
    with store.transaction() as db:
        assert (
            db.execute("SELECT 1 FROM sqlite_master WHERE name='creative_artifacts'").fetchone()
            is None
        )


def test_read_projections_are_bounded_and_cannot_fetch_another_world_or_invalid_uuid(tmp_path):
    store, registry = fixture(tmp_path)
    created = add(store, registry)
    listing = registry.list(limit=1)
    assert len(listing) == 1
    assert "data" not in listing[0] and "spec" not in listing[0]
    assert len(json.dumps(listing)) < 4000
    assert registry.get(str(uuid4())) is None
    assert registry.original(str(uuid4())) is None
    for limit in (0, 31, True):
        with pytest.raises(ArtifactError):
            registry.list(limit=limit)
    with pytest.raises(ArtifactError):
        registry.get("../../secrets")
    assert registry.original(created["id"])["byte_length"] == len(
        registry.original(created["id"])["data"]
    )


def test_titles_and_specifications_cannot_smuggle_credentials_or_control_characters(tmp_path):
    store, registry = fixture(tmp_path)
    spec, result = creative()
    with store.transaction() as db:
        provenance = source(store, result, db)
        for title in ("", "\n", "x" * 201, "A\x00title", "sk-" + "fake-key-shaped-value-" * 3):
            with pytest.raises(ValueError):
                registry.create(title, result, spec, db=db, **provenance)
    assert not registry.list()


def test_original_read_detects_corruption_before_serving_bytes(tmp_path):
    store, registry = fixture(tmp_path)
    created = add(store, registry)
    original = registry.original(created["id"])
    with store.transaction() as db:
        # Simulate offline corruption, deliberately bypassing immutable-write
        # protection only in this disposable test database.
        db.execute("DROP TRIGGER creative_no_update")
        db.execute(
            "UPDATE creative_artifacts SET data=? WHERE id=?",
            (b"x" * len(original["data"]), created["id"]),
        )
    with pytest.raises(ArtifactError, match="integrity"):
        registry.original(created["id"])


def test_preallocated_id_links_immutable_result_event_and_idempotent_original(tmp_path):
    store, registry = fixture(tmp_path)
    spec, result = creative()
    identifier = str(uuid4())
    with store.transaction() as db:
        provenance = source(
            store, result, db, metadata={"artifact_id": identifier, "sha256": result.sha256}
        )
        original_event = dict(
            db.execute(
                "SELECT * FROM events WHERE id=?", (provenance["source_event_id"],)
            ).fetchone()
        )
        first = registry.create(
            "Original", result, spec, artifact_id=identifier, db=db, **provenance
        )
        assert first["id"] == identifier
        assert (
            registry.create("Original", result, spec, artifact_id=identifier, db=db, **provenance)
            == first
        )
        assert registry.create("Original", result, spec, db=db, **provenance) == first
        assert (
            dict(
                db.execute(
                    "SELECT * FROM events WHERE id=?", (provenance["source_event_id"],)
                ).fetchone()
            )
            == original_event
        )
    assert registry.original(identifier)["data"] == result.data
    assert len(registry.list()) == 1


def test_preallocated_id_rejects_noncanonical_collision_and_conflicting_event_links(tmp_path):
    store, registry = fixture(tmp_path)
    spec, result = creative()
    identifier = str(uuid4())
    with store.transaction() as db:
        provenance = source(store, result, db)
        for invalid in (
            identifier.upper(),
            identifier.replace("-", ""),
            "{" + identifier + "}",
            "not-a-uuid",
            True,
        ):
            with pytest.raises(ArtifactError, match="UUID"):
                registry.create("Original", result, spec, artifact_id=invalid, db=db, **provenance)
        registry.create("Original", result, spec, artifact_id=identifier, db=db, **provenance)
        with pytest.raises(ArtifactError, match="different immutable"):
            registry.create("Original", result, spec, artifact_id=str(uuid4()), db=db, **provenance)
        second = source(store, result, db)
        with pytest.raises(ArtifactError, match="already belongs"):
            registry.create(
                "Another operation", result, spec, artifact_id=identifier, db=db, **second
            )
        third = source(
            store, result, db, metadata={"artifact_id": str(uuid4()), "sha256": result.sha256}
        )
        with pytest.raises(ArtifactError, match="result event"):
            registry.create(
                "Wrong event link", result, spec, artifact_id=str(uuid4()), db=db, **third
            )
    assert len(registry.list()) == 1
