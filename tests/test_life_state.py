from datetime import UTC, datetime, timedelta

import pytest

from app.domain import Decision, FakeModelProvider, ProviderUnavailable
from app.engine import Engine
from app.life import initial_state
from app.storage import Store


class FakeClock:
    def __init__(self):
        self.time = datetime(2026, 11, 5, tzinfo=UTC)

    def now(self):
        return self.time

    def advance(self, seconds):
        self.time += timedelta(seconds=seconds)


class Provider(FakeModelProvider):
    name = "independent-test"

    def __init__(self, decision):
        self.decision = decision
        self.calls = 0

    def decide(self, context):
        self.calls += 1
        self.last_context = context
        return self.decision


def life(store):
    with store.transaction() as db:
        return store.get(db, "life_state")


def test_sourced_transitions_and_finish_existing_project(tmp_path):
    clock = FakeClock()
    provider = Provider(
        Decision(kind="write", reason="project", text="Actual result", project_id="a")
    )
    engine = Engine(Store(tmp_path), provider, clock)
    assert engine.step()
    state = life(engine.store)
    assert engine.store.state()["events"][0]["created_at"] == clock.now().isoformat()
    assert engine.store.state()["projects"][0]["updated_at"] == clock.now().isoformat()
    assert state["signals"]["energy"] < initial_state(provider.name)["signals"]["energy"]
    assert state["simulation"]
    assert state["source_operation_id"] == engine.store.state()["events"][0]["operation_id"]
    assert state["source_event_id"] == engine.store.state()["events"][0]["id"]
    assert engine.context()["candidate_intentions"][0]["project_id"] == "a"
    provider.decision = Decision(kind="finish", reason="done", project_id="a")
    assert engine.step()
    assert engine.store.state()["projects"][0]["status"] == "done"
    assert life(engine.store)["source_kind"] == "finish"
    before = engine.store.state()["events"]
    with pytest.raises(ValueError):
        engine.step()
    assert [e for e in engine.store.state()["events"] if e["kind"] != "error"] == before
    assert engine.store.state()["events"][0]["kind"] == "error"
    assert life(engine.store)["signals"]["frustration"] > 0
    assert (
        life(engine.store)["source_operation_id"]
        == engine.store.state()["last_error"]["operation_id"]
    )
    failed_event = engine.store.event_by_id(life(engine.store)["source_event_id"], provider.name)
    assert failed_event["kind"] == "error"
    assert '"epistemic": "attempt_failed"' in failed_event["metadata"]
    failure_id = failed_event["id"]
    engine.pause(False)
    provider.decision = Decision(
        kind="write", reason="new", text="Another result", project_id="new"
    )
    assert engine.step()
    assert engine.store.state()["last_error"] is None
    assert engine.store.event_by_id(failure_id, provider.name)["kind"] == "error"


def test_rest_recovery_after_restart_uses_injected_time_without_fake_events(tmp_path):
    clock = FakeClock()
    provider = Provider(Decision(kind="rest", reason="rest", rest_seconds=3600))
    engine = Engine(Store(tmp_path), provider, clock)
    engine.step()
    before = engine.store.state()["events"]
    energy = life(engine.store)["signals"]["energy"]
    clock.advance(1800)
    restarted = Engine(Store(tmp_path), provider, clock)
    assert not restarted.step()
    assert provider.calls == 1
    assert life(restarted.store)["signals"]["energy"] == energy
    assert restarted.context()["life_state"]["signals"]["energy"] > energy
    assert restarted.store.state()["events"] == before
    clock.advance(1800)
    provider.decision = Decision(
        kind="write", reason="continue", text="Rested result", project_id="rested"
    )
    restarted.step()
    assert life(restarted.store)["signals"]["energy"] > energy
    assert not life(restarted.store)["recovery_notice"]["provisional"]
    assert len(restarted.store.state()["events"]) == len(before) + 2


def test_duplicate_artifact_is_rejected_without_success_and_blocks_retries(tmp_path):
    provider = Provider(Decision(kind="write", reason="a", text="Identical output", project_id="a"))
    engine = Engine(Store(tmp_path), provider)
    engine.step()
    before = engine.store.state()
    with pytest.raises(ValueError):
        engine.step()
    after = engine.store.state()
    assert before["projects"] == after["projects"]
    assert before["events"] == [e for e in after["events"] if e["kind"] != "error"]
    assert after["events"][0]["kind"] == "error"
    assert after["paused"]
    assert not engine.step()
    assert provider.calls == 2


def test_chat_priority_and_sourced_social_signal(tmp_path):
    engine = Engine(Store(tmp_path), FakeModelProvider())
    with engine.chat_lock:
        assert not engine.step()
    engine.chat("Привет")
    state = life(engine.store)
    assert state["source_kind"] == "chat"
    assert state["source_operation_id"] == engine.store.state()["events"][0]["operation_id"]
    assert state["signals"]["social_drive"] < 0.5


def test_signals_are_bounded_and_do_not_prescribe_interests(tmp_path):
    engine = Engine(Store(tmp_path), FakeModelProvider())
    for _ in range(40):
        engine.chat("hello")
    state = life(engine.store)
    assert len(state["changes"]) == 12
    assert all(
        (-1 if key == "valence" else 0) <= value <= 1 for key, value in state["signals"].items()
    )
    assert not engine.store.state()["interests"]


def test_explicit_original_event_ids_are_resolved_and_required(tmp_path):
    provider = Provider(
        Decision(kind="write", reason="a", text="Original source", project_id="source")
    )
    engine = Engine(Store(tmp_path), provider)
    engine.step()
    source_id = engine.store.state()["events"][0]["id"]
    provider.decision = Decision(kind="read", reason="open original", source_event_ids=[source_id])
    assert engine.step()
    assert "Original source" in engine.store.state()["events"][0]["detail"]
    provider.decision = Decision(
        kind="reflect",
        reason="based on source",
        text="Provisional inference",
        source_event_ids=[source_id],
    )
    assert engine.step()
    assert str(source_id) in engine.store.state()["events"][0]["metadata"]
    provider.decision = Decision(kind="read", reason="missing", source_event_ids=[999999])
    before = engine.store.state()["events"]
    with pytest.raises(ValueError):
        engine.step()
    assert [e for e in engine.store.state()["events"] if e["kind"] != "error"] == before
    assert engine.store.state()["events"][0]["kind"] == "error"


@pytest.mark.parametrize("operation", ["step", "chat"])
def test_trusted_quota_diagnostic_never_persists_raw_exception(tmp_path, operation):
    class Quota(ProviderUnavailable):
        failure_code = "provider_quota_exhausted"
        public_message = "У API-аккаунта OpenAI закончились кредиты. Пополните баланс API, затем возобновите автономию вручную."

    class EmptyCredit(FakeModelProvider):
        def decide(self, context):
            raise Quota("sk-test-secret raw HTTP body prompt")

        def reply(self, text, context):
            raise Quota("sk-test-secret raw HTTP body prompt")

    engine = Engine(Store(tmp_path), EmptyCredit())
    with pytest.raises(Quota):
        engine.step() if operation == "step" else engine.chat("hello")
    state = engine.store.state()
    assert state["paused"]
    assert state["last_error"]["code"] == "provider_quota_exhausted"
    assert state["last_error"]["message"] == Quota.public_message
    assert state["events"][0]["detail"] == Quota.public_message
    assert life(engine.store)["source_event_id"] == state["events"][0]["id"]
    assert "sk-test-secret" not in str(state)
    assert "raw HTTP body" not in str(state)


@pytest.mark.parametrize(
    "artifact_kind,epistemic",
    [
        ("note", "authored_text"),
        ("fiction", "fiction"),
        ("hypothesis", "hypothesis"),
        ("design", "design_not_executed"),
    ],
)
def test_authored_artifact_epistemic_kind_is_not_a_lived_fact(tmp_path, artifact_kind, epistemic):
    import json

    provider = Provider(
        Decision(
            kind="write",
            reason="Create an original work",
            text="Invented content, not an event in my life.",
            project_id="original",
            artifact_kind=artifact_kind,
        )
    )
    engine = Engine(Store(tmp_path), provider)
    assert engine.step()
    event = engine.store.state()["events"][0]
    metadata = json.loads(event["metadata"])
    assert metadata["artifact_kind"] == artifact_kind
    assert metadata["epistemic"] == epistemic
    assert (
        engine.store.project_by_id("original", provider.name)["content"] == provider.decision.text
    )
    assert not engine.store.state()["interests"]
    capabilities = provider.last_context["available_actions"]
    assert capabilities["write"]["forms"] == ["note", "fiction", "hypothesis", "design"]
    assert "not priority" in capabilities["candidate_order"]
