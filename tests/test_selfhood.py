import json
from datetime import UTC, datetime, timedelta

import pytest

from app import selfhood
from app.domain import Appraisal, Decision, FakeModelProvider
from app.engine import Engine
from app.storage import Store


class Clock:
    def __init__(self, at):
        self.time = at

    def now(self):
        return self.time


class Scripted(FakeModelProvider):
    name = "independent-test"

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.contexts = []

    def decide(self, context):
        self.contexts.append(context)
        return self.outcomes.pop(0)


DAY = datetime(2026, 11, 6, 10, 0, tzinfo=UTC)  # 12:00 local
NIGHT = datetime(2026, 11, 6, 22, 30, tzinfo=UTC)  # 00:30 local


def get(store, key):
    with store.transaction() as db:
        return store.get(db, key)


def write(text, appraisal=None):
    return Decision(
        kind="write", reason="w", text=text, project_id="p", project_title="P", appraisal=appraisal
    )


def sleep(ids=()):
    return Decision(
        kind="sleep",
        reason="ночь",
        text=json.dumps({"self_model": "Меня тянет к осьминогам.", "day_note": "Писал."}),
        source_event_ids=list(ids),
    )


def test_night_window_and_wake_time():
    assert selfhood.night_id(DAY) is None
    assert selfhood.night_id(NIGHT) == "2026-11-06"
    assert selfhood.night_id(datetime(2026, 11, 6, 21, 30, tzinfo=UTC)) == "2026-11-06"
    assert selfhood.next_morning(NIGHT) == datetime(2026, 11, 7, 5, 0, tzinfo=UTC)


def test_sleep_rewrites_self_model_and_wakes_in_morning(tmp_path):
    clock = Clock(DAY)
    provider = Scripted([write("первая запись"), sleep()])
    engine = Engine(Store(tmp_path), provider, clock, sleep_enabled=True)
    assert engine.step()
    assert provider.contexts[0]["self"]["self_model"] == ""
    assert "sleep" not in provider.contexts[0]["available_actions"]
    clock.time = NIGHT
    assert engine.step()
    night_context = provider.contexts[1]
    assert list(night_context["available_actions"]) == ["sleep"]
    assert night_context["sleep"]["day_review"]["events"]
    assert get(engine.store, "self_model")["text"] == "Меня тянет к осьминогам."
    assert get(engine.store, "autobiography")[0]["note"] == "Писал."
    assert get(engine.store, "wake_at") == selfhood.next_morning(NIGHT).isoformat()
    assert get(engine.store, "life_state")["signals"]["energy"] >= 0.95
    # Same night: already slept and resting until morning.
    assert engine.step() is False


def test_night_rejects_other_actions_and_day_rejects_sleep(tmp_path):
    engine = Engine(Store(tmp_path), Scripted([write("x")]), Clock(NIGHT), sleep_enabled=True)
    with pytest.raises(ValueError):
        engine.step()
    engine = Engine(Store(tmp_path / "b"), Scripted([sleep()]), Clock(DAY), sleep_enabled=True)
    with pytest.raises(ValueError):
        engine.step()


def test_appraisal_shapes_preferences_and_signals(tmp_path):
    clock = Clock(DAY)
    provider = Scripted([write("a")])
    engine = Engine(Store(tmp_path), provider, clock)
    assert engine.step()
    with engine.store.transaction() as db:
        target = db.execute("SELECT max(id) FROM events WHERE kind='write'").fetchone()[0]
    provider.outcomes.append(
        write("b", Appraisal(about_event_id=target, interest=0.9, pleasure=0.8, note="живо"))
    )
    before = get(engine.store, "life_state")["signals"]["curiosity"]
    assert engine.step()
    preferences = get(engine.store, "preferences")
    assert preferences["project:p"]["n"] == 1
    assert get(engine.store, "life_state")["signals"]["curiosity"] > before
    context = engine.context()
    assert context["own_appraisals"]["drawn_to"][0]["last_note"] == "живо"


def test_unknown_appraisal_target_is_ignored(tmp_path):
    engine = Engine(
        Store(tmp_path),
        Scripted([write("a", Appraisal(about_event_id=9999, interest=1, pleasure=1))]),
        Clock(DAY),
    )
    assert engine.step()
    assert get(engine.store, "preferences") is None


def test_old_unkept_memories_fade_but_kept_ones_stay():
    now = DAY
    old = (now - timedelta(days=10)).isoformat()
    fresh = (now - timedelta(hours=2)).isoformat()
    memories = [
        {"id": 1, "created_at": old},
        {"id": 2, "created_at": old},
        {"id": 3, "created_at": fresh},
    ]
    assert selfhood.remembered(memories, None, now) == memories
    assert [m["id"] for m in selfhood.remembered(memories, [2], now)] == [2, 3]
