import hashlib
import json
import threading
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.artifacts import ArtifactError, ArtifactRegistry
from app.backup import copy_database
from app.creative import render_svg, validate_midi, validate_svg
from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.storage import Store


class Scripted(FakeModelProvider):
    name = "openai"

    def __init__(self, decision):
        self.decision = decision

    def decide(self, context):
        return self.decision


class Clock:
    def now(self):
        return datetime(2026, 11, 6, 12, tzinfo=UTC)


SVG = {
    "width": 128,
    "height": 128,
    "palette": ["#112233"],
    "elements": [
        {"kind": "rect", "x": 10, "y": 20, "width": 40, "height": 30, "fill": 0},
    ],
}
MIDI = {
    "tempo_bpm": 120,
    "notes": [
        {"pitch": 60, "velocity": 80, "start_tick": 0, "duration_tick": 480},
    ],
}


def creation(kind="svg", **changes):
    return Decision(
        kind="create_" + kind,
        reason="Choose an original bounded artifact",
        project_title="Chosen title",
        text=json.dumps(SVG if kind == "svg" else MIDI),
        **changes,
    )


def fixture(tmp_path, decision=None, world="resident"):
    store = Store(tmp_path, world_id=world)
    engine = Engine(store, Scripted(decision or creation()), clock=Clock())
    return store, engine, ArtifactRegistry(store.path, world)


@pytest.mark.parametrize(
    "kind,header,validator", [("svg", b"<svg", validate_svg), ("midi", b"MThd", validate_midi)]
)
def test_real_validated_bytes_event_identity_and_backup_survive_provider_swap(
    tmp_path, kind, header, validator
):
    store, engine, registry = fixture(tmp_path / "live", creation(kind))
    assert engine.step()
    artifact = registry.list()[0]
    original = registry.original(artifact["id"])
    assert original["data"].startswith(header)
    assert hashlib.sha256(original["data"]).hexdigest() == artifact["sha256"]
    validator(original["data"])
    event = next(row for row in store.history("ollama") if row["kind"] == "create_" + kind)
    metadata = json.loads(event["metadata"])
    assert metadata["artifact_id"] == artifact["id"]
    assert event["id"] == artifact["source_event_id"]
    assert event["operation_id"] == artifact["operation_id"]
    assert metadata["perception"] == "not_recorded" and metadata["quality"] == "not_assessed"
    assert store.state("ollama")["wake_at"] is None
    assert not any(row["kind"] == "rest" for row in store.history("ollama"))
    copy_database(store.path, tmp_path / "restored" / "life.sqlite3")
    restored = Store(tmp_path / "restored", world_id="resident")
    assert (
        ArtifactRegistry(restored.path, "resident").original(artifact["id"])["data"]
        == original["data"]
    )
    assert store.state("ollama")["character"] == restored.state("ollama")["character"]


def test_explicit_read_is_original_specification_not_visual_or_audio_perception(tmp_path):
    store, engine, registry = fixture(tmp_path)
    assert engine.step()
    artifact = registry.list()[0]
    engine.provider = Scripted(
        Decision(
            kind="read_artifact",
            reason="Read original specification",
            artifact_id=artifact["id"],
            source_limit=1,
        )
    )
    assert engine.step()
    event = next(row for row in store.history("openai") if row["kind"] == "read_artifact")
    assert json.loads(event["metadata"])["spec_items"] == 1
    context = engine.context()
    excerpt = context["artifact_reads"][0]
    assert excerpt["artifact_id"] == artifact["id"]
    assert excerpt["spec"]["elements"][0]["x"] == 10
    assert excerpt["perception"] == "specification_only_not_visual_or_audio"
    assert len(json.dumps(context, ensure_ascii=False).encode()) <= 12000
    assert registry.original(artifact["id"])["sha256"] == artifact["sha256"]


def test_parent_version_preserves_old_bytes_and_cross_world_parent_or_read_is_rejected(tmp_path):
    _, engine, registry = fixture(tmp_path)
    assert engine.step()
    parent = registry.list()[0]
    before = registry.original(parent["id"])["data"]
    engine.provider = Scripted(creation(parent_artifact_id=parent["id"]))
    assert engine.step()
    assert any(row["parent_id"] == parent["id"] for row in registry.list())
    assert registry.original(parent["id"])["data"] == before
    _, foreign, other = fixture(tmp_path, creation(parent_artifact_id=parent["id"]), "other")
    with pytest.raises(ArtifactError):
        foreign.step()
    assert other.list() == []
    foreign.pause(False)
    foreign.provider = Scripted(
        Decision(kind="read_artifact", reason="Attempt foreign read", artifact_id=parent["id"])
    )
    with pytest.raises(ValueError, match="another world"):
        foreign.step()
    assert not any(
        row["kind"] in {"create_svg", "read_artifact"} for row in foreign.store.history("openai")
    )
    assert len(registry.list()) == 2


@pytest.mark.parametrize(
    "payload",
    [
        "I created an image",
        "{}",
        '{"width":128,"height":128,"palette":["#112233"],"elements":[{"kind":"script","text":"alert(1)"}]}',
    ],
)
def test_claim_or_malformed_spec_never_records_creation_or_rest(tmp_path, payload):
    store, engine, registry = fixture(
        tmp_path,
        Decision(kind="create_svg", reason="Attempt creation", project_title="Title", text=payload),
    )
    with pytest.raises((ValueError, ValidationError)):
        engine.step()
    assert registry.list() == []
    assert not any(
        row["kind"] in {"create_svg", "intention", "rest"} for row in store.history("openai")
    )
    assert store.state("openai")["paused"]


def test_stale_pause_discards_generated_bytes_before_commit_and_generation_is_outside_db(
    tmp_path, monkeypatch
):
    store, engine, registry = fixture(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def blocked(spec):
        with store.transaction() as db:
            assert db.execute("SELECT 1").fetchone()[0] == 1
        entered.set()
        assert release.wait(5)
        return render_svg(spec)

    monkeypatch.setattr("app.engine.render_svg", blocked)
    result = []
    worker = threading.Thread(target=lambda: result.append(engine.step()))
    worker.start()
    try:
        assert entered.wait(5)
        engine.pause(True)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and result == [False]
    assert registry.list() == []
    assert not any(row["kind"] == "create_svg" for row in store.history("openai"))


def test_registry_failure_after_insert_rolls_back_event_artifact_and_success_counter(
    tmp_path, monkeypatch
):
    store, engine, registry = fixture(tmp_path)
    create = ArtifactRegistry.create

    def fail_after_insert(self, *args, **kwargs):
        create(self, *args, **kwargs)
        raise RuntimeError("Injected controller failure")

    monkeypatch.setattr(ArtifactRegistry, "create", fail_after_insert)
    with pytest.raises(RuntimeError):
        engine.step()
    assert registry.list() == []
    assert not any(
        row["kind"] in {"create_svg", "intention", "rest"} for row in store.history("openai")
    )
    assert engine.context()["step"] == 0


def test_daily_quota_failure_does_not_leave_twenty_first_success_or_artifact(tmp_path):
    store, engine, registry = fixture(tmp_path)
    for _ in range(20):
        assert engine.step()
    with pytest.raises(ArtifactError, match="quota"):
        engine.step()
    assert len(registry.list()) == 20
    assert (
        len([row for row in store.history("openai", limit=100) if row["kind"] == "create_svg"])
        == 20
    )
    assert engine.context()["step"] == 20
    assert engine.context()["paused"]
