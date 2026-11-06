from datetime import UTC, datetime, timedelta

import pytest

from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.provider_registry import ModelOutputError
from app.storage import Store


class FakeClock:
    def __init__(self):
        self.time = datetime(2026, 11, 5, tzinfo=UTC)

    def now(self):
        return self.time

    def advance(self, seconds):
        self.time += timedelta(seconds=seconds)


class Scripted(FakeModelProvider):
    name = "independent-test"

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)

    def decide(self, context):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def state(store, key):
    with store.transaction() as db:
        return store.get(db, key)


def bad_read():
    return Decision(kind="read", reason="r", source_event_ids=[999999])


def write(text):
    return Decision(kind="write", reason="w", text=text, project_id="p", project_title="P")


def test_rejected_decision_backs_off_without_pausing(tmp_path):
    clock = FakeClock()
    engine = Engine(
        Store(tmp_path), Scripted([bad_read(), write("ok")]), clock, max_soft_failures=2
    )
    with pytest.raises(ValueError):
        engine.step()
    assert state(engine.store, "paused") is False
    assert state(engine.store, "soft_failure_streak") == 1
    assert engine.step() is False  # still backing off
    clock.advance(301)
    assert engine.step() is True
    assert state(engine.store, "soft_failure_streak") == 0


def test_invalid_model_output_is_soft(tmp_path):
    clock = FakeClock()
    error = ModelOutputError("bad")
    error.failure_code = "model_invalid_output"
    engine = Engine(Store(tmp_path), Scripted([error]), clock, max_soft_failures=2)
    with pytest.raises(ModelOutputError):
        engine.step()
    assert state(engine.store, "paused") is False


def test_streak_limit_pauses(tmp_path):
    clock = FakeClock()
    engine = Engine(Store(tmp_path), Scripted([bad_read()] * 3), clock, max_soft_failures=2)
    for expected_pause in (False, False, True):
        with pytest.raises(ValueError):
            engine.step()
        assert state(engine.store, "paused") is expected_pause
        clock.advance(3600)
    assert state(engine.store, "last_error")["code"] == "step_failed"


def test_default_engine_stays_strict(tmp_path):
    engine = Engine(Store(tmp_path), Scripted([bad_read()]), FakeClock())
    with pytest.raises(ValueError):
        engine.step()
    assert state(engine.store, "paused") is True


def test_world_events_are_deterministic_and_in_context(tmp_path):
    from app.world_events import world_events

    now = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)  # 14:00 local
    lib = [{"id": "s1", "title": "Каштанка"}]
    first = world_events(now, "w", lib)
    assert first == world_events(now, "w", lib)
    assert first["season"] == "осень" and first["part_of_day"] == "день"
    engine = Engine(Store(tmp_path), Scripted([]), FakeClock())
    assert "part_of_day" in engine.context()["world_events"]


def test_denied_fetch_is_soft(tmp_path):
    from app.network import NetworkDenied

    class Denying:
        def policy(self):
            return {"enabled": True, "allowed_hosts": ["example.org"]}

        def fetch(self, url):
            raise NetworkDenied("quota")

    fetch = Decision(kind="fetch_source", reason="f", source_url="https://example.org/")
    engine = Engine(
        Store(tmp_path), Scripted([fetch]), FakeClock(), fetcher=Denying(), max_soft_failures=2
    )
    with pytest.raises(NetworkDenied):
        engine.step()
    assert state(engine.store, "paused") is False
