import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app import mind
from app.domain import Appraisal, Decision, FakeModelProvider
from app.engine import Engine
from app.mind import DeskChange, MemoryNote
from app.network import WebGateway, feed_items
from app.provider_registry import cache_friendly
from app.storage import Store

DAY = datetime(2026, 11, 6, 10, 0, tzinfo=UTC)


class Clock:
    def __init__(self, at):
        self.time = at

    def now(self):
        return self.time


class Scripted(FakeModelProvider):
    name = "independent-test"

    def __init__(self, outcomes=()):
        self.outcomes = list(outcomes)
        self.contexts = []

    def decide(self, context):
        self.contexts.append(context)
        return self.outcomes.pop(0)


def write(text, **extra):
    return Decision(kind="write", reason="w", text=text, project_id="p", project_title="P", **extra)


def get(store, key):
    with store.transaction() as db:
        return store.get(db, key)


def last_event_id(store, kind):
    with store.transaction() as db:
        return db.execute("SELECT max(id) FROM events WHERE kind=?", (kind,)).fetchone()[0]


def test_cache_order_puts_stable_parts_first_and_keeps_everything():
    context = {"now": 1, "events": [], "self": {}, "zeta": 2, "available_actions": {}}
    ordered = cache_friendly(context)
    assert ordered == context
    keys = list(ordered)
    assert keys[0] == "available_actions" and keys[-1] == "now"
    assert keys.index("self") < keys.index("zeta") < keys.index("events")


def test_desk_pins_events_and_notes_and_unpins(tmp_path):
    store = Store(tmp_path)
    clock = Clock(DAY)
    provider = Scripted(
        [
            write("Осьминог думает руками"),
            write("b", desk=DeskChange(pin_event_id=2, pin_note="Вернуться к щупальцам")),
            write("c", desk=DeskChange(unpin_index=2)),
        ]
    )
    engine = Engine(store, provider, clock)
    assert engine.step()
    assert engine.step()
    desk = engine.context()["desk"]
    assert desk[0]["event_id"] == 2 and desk[1]["note"] == "Вернуться к щупальцам"
    assert engine.step()
    assert len(engine.context()["desk"]) == 1


def test_anthology_keeps_fragment_with_reason(tmp_path):
    store = Store(tmp_path)
    provider = Scripted([write("Свет падал косо на воду.")])
    engine = Engine(store, provider, Clock(DAY))
    assert engine.step()
    source = last_event_id(store, "write")
    provider.outcomes.append(
        Decision(
            kind="keep_fragment",
            reason="Мне нравится косой свет",
            text="Свет падал косо",
            source_event_ids=[source],
        )
    )
    assert engine.step()
    view = engine.context()["anthology"]
    assert view["size"] == 1 and view["leafed_through"][0]["why"] == "Мне нравится косой свет"
    with pytest.raises(ValidationError):
        Decision(kind="keep_fragment", reason="r", text="x")


def test_reminder_comes_back_when_due_and_is_let_go(tmp_path):
    store = Store(tmp_path)
    clock = Clock(DAY)
    provider = Scripted(
        [
            write("a", remind_later="Перечитать начало", remind_after_hours=3),
            write("b"),
            write("c"),
            write("d"),
        ]
    )
    engine = Engine(store, provider, clock)
    assert engine.step()
    assert "reminders" not in engine.context()
    clock.time = DAY + timedelta(hours=4)
    assert engine.step()
    assert provider.contexts[1]["reminders"][0]["text"] == "Перечитать начало"
    assert engine.step()
    assert engine.step()
    assert "reminders" not in provider.contexts[3]


def test_reminder_for_the_visitor_appears_in_conversation(tmp_path):
    store = Store(tmp_path)
    provider = Scripted([write("a", remind_later="Спросить про горы", remind_after_hours=0)])
    seen = []
    provider.reply = lambda text, context: seen.append(context.get("reminders")) or "да"
    engine = Engine(store, provider, Clock(DAY))
    assert engine.step()
    engine.chat("привет")
    assert seen[0][0]["text"] == "Спросить про горы"


def test_letter_stays_sealed_until_its_day(tmp_path):
    store = Store(tmp_path)
    clock = Clock(DAY)
    letter = Decision(
        kind="write_letter", reason="на память", text="Привет из ноября", open_after_days=2
    )
    provider = Scripted([letter, write("a"), write("b"), write("c")])
    engine = Engine(store, provider, clock)
    assert engine.step()
    event = engine.context()["events"][0]
    assert "Привет из ноября" not in event["detail"]
    assert engine.context()["letters"]["sealed_waiting"] == 1
    assert engine.step()
    assert not provider.contexts[1]["letters"]["arrived"]
    clock.time = DAY + timedelta(days=2, minutes=1)
    assert engine.step()
    assert provider.contexts[2]["letters"]["arrived"][0]["from_you_then"] == "Привет из ноября"
    assert engine.step()
    assert not provider.contexts[3]["letters"]["arrived"]
    with pytest.raises(ValidationError):
        Decision(kind="write_letter", reason="r", text="x")


def test_memory_note_is_attached_to_the_old_moment(tmp_path):
    store = Store(tmp_path)
    provider = Scripted([write("Первое наблюдение")])
    engine = Engine(store, provider, Clock(DAY))
    assert engine.step()
    target = last_event_id(store, "write")
    provider.outcomes.append(
        write("второе", memory_note=MemoryNote(event_id=target, note="Теперь вижу иначе"))
    )
    assert engine.step()
    original = next(e for e in engine.context()["events"] if e["id"] == target)
    assert original["detail"] == "Первое наблюдение"
    assert original["your_later_note"] == "Теперь вижу иначе"


def test_reading_tracks_bookmark_and_familiarity(tmp_path):
    store = Store(tmp_path)
    source = store.add_source(
        "independent-test",
        "Книга",
        "х" * 5000,
        "https://example.org/b",
        privacy="public",
        allow_cloud=True,
    )
    reads = [
        Decision(
            kind="read_source",
            reason="читаю",
            source_id=source["id"],
            source_offset=0,
            source_limit=2000,
        ),
        Decision(
            kind="read_source",
            reason="дальше",
            source_id=source["id"],
            source_offset=2000,
            source_limit=2000,
        ),
        Decision(
            kind="read_source",
            reason="ещё",
            source_id=source["id"],
            source_offset=0,
            source_limit=100,
        ),
    ]
    engine = Engine(store, Scripted(reads), Clock(DAY))
    assert engine.step() and engine.step()
    state = engine.context()["reading"][0]
    assert state["bookmark_offset"] == 4000 and state["read_percent"] == 80
    assert engine.step()
    assert "familiarity" in engine.context()["reading"][0]


def test_time_sense_and_three_level_mood(tmp_path):
    store = Store(tmp_path)
    clock = Clock(DAY)
    engine = Engine(store, Scripted([write("a")]), clock)
    assert engine.step()
    target = last_event_id(store, "write")
    provider = engine.provider
    provider.outcomes.append(
        write("b", appraisal=Appraisal(about_event_id=target, interest=0.9, pleasure=0.8))
    )
    clock.time = DAY + timedelta(hours=2)
    assert engine.step()
    context = engine.context()
    assert context["time_sense"]["you_exist_for"] == "2 ч"
    assert context["time_sense"]["visitor_last_wrote"] == "never"
    assert context["affect"]["mood_today"]["pleasure"] == 0.8
    # A strongly felt moment does not fade from recall.
    assert target in mind.protected_memories(store, store.transaction().__enter__())


def test_salient_memory_survives_forgetting(tmp_path):
    store = Store(tmp_path)
    with store.transaction() as db:
        store.set(db, "kept_memories", [])
        mind.note_salience(store, db, {"event_id": 7, "interest": 0.1, "pleasure": -0.9})
        mind.note_salience(store, db, {"event_id": 8, "interest": 0.1, "pleasure": 0.1})
        assert mind.protected_memories(store, db) == [7]


def test_mirror_counts_the_week(tmp_path):
    store = Store(tmp_path)
    engine = Engine(store, Scripted([write("a"), write("b")]), Clock(DAY))
    assert engine.step() and engine.step()
    with store.transaction() as db:
        facts = mind.mirror(store, db, "independent-test", DAY + timedelta(hours=1))
    assert facts["actions_by_part_of_day"]["день"]["write"] == 2
    assert facts["most_worked_projects"] == {"p": 2}


def test_old_work_is_offered_after_two_days(tmp_path):
    store = Store(tmp_path)
    clock = Clock(DAY)
    engine = Engine(store, Scripted([write("Давний текст")]), clock)
    assert engine.step()
    assert "old_work" not in engine.context()
    clock.time = DAY + timedelta(days=3)
    assert engine.context()["old_work"]["opening"] == "Давний текст"


def test_sleep_keeps_open_questions_and_lessons(tmp_path):
    clock = Clock(DAY.replace(hour=21, minute=30))
    night = {
        "self_model": "Я.",
        "day_note": "День.",
        "open_questions": ["Почему меня тянет к морю?"],
        "lessons": ["Повторение без цели утомляет"],
    }
    provider = Scripted([Decision(kind="sleep", reason="ночь", text=json.dumps(night))])
    engine = Engine(Store(tmp_path), provider, clock, sleep_enabled=True)
    assert engine.step()
    context = engine.context()
    assert context["open_questions"] == ["Почему меня тянет к морю?"]
    assert context["lessons"] == ["Повторение без цели утомляет"]


class Muser(Scripted):
    def __init__(self, outcomes=()):
        super().__init__(outcomes)
        self.mused = []

    def muse(self, context):
        self.mused.append(context)
        return "Интересно, помнит ли вода форму волны."


def test_mind_wanders_only_in_long_rest_and_rarely(tmp_path):
    store = Store(tmp_path)
    clock = Clock(DAY)
    provider = Muser([Decision(kind="rest", reason="устал", rest_seconds=3600)])
    engine = Engine(store, provider, clock, wandering_enabled=True)
    assert not engine.wander()
    assert engine.step()
    clock.time = DAY + timedelta(minutes=1)
    assert engine.wander()
    assert not engine.wander()  # at most every half hour
    clock.time = DAY + timedelta(minutes=35)
    assert engine.wander()
    assert len(provider.mused) == 2
    assert "events" not in provider.mused[0] and "recent" in provider.mused[0]
    thoughts = get(store, "thoughts")
    assert thoughts[-1]["while"] == "wandering"
    assert engine.context()["events"][0]["kind"] == "wander"


def test_wandering_is_off_without_permission(tmp_path):
    provider = Muser([Decision(kind="rest", reason="r", rest_seconds=3600)])
    engine = Engine(Store(tmp_path), provider, Clock(DAY))
    assert engine.step()
    assert not engine.wander()


def test_daily_feed_items_are_short_and_openable(tmp_path):
    feed = {
        "tfa": {"titles": {"normalized": "Осьминоги"}, "extract": "<b>Умные</b> животные"},
        "news": [{"story": "<a>Событие</a> произошло", "links": [{"title": "Событие"}]}],
        "mostread": {"articles": [{"titles": {"normalized": "Луна"}, "description": "спутник"}]},
        "onthisday": [{"year": 1969, "text": "Высадка", "pages": [{"title": "Аполлон-11"}]}],
    }
    items = feed_items(feed)
    assert [i["kind"] for i in items] == ["featured_article", "news", "most_read", "on_this_day"]
    assert items[0]["text"] == "Умные животные"
    assert items[0]["url"].startswith("https://ru.wikipedia.org/wiki/")
    store = Store(tmp_path)
    calls = []

    def transport(url, address, timeout, max_bytes):
        calls.append(url)
        return {"status": 200, "headers": {}, "body": json.dumps(feed).encode()}

    gateway = WebGateway(store, resolver=lambda host: ["93.184.216.34"], transport=transport)
    assert not gateway.refresh_daily_feed(DAY)  # network disabled
    gateway.set_policy(True, ["ru.wikipedia.org"])
    assert gateway.refresh_daily_feed(DAY)
    assert not gateway.refresh_daily_feed(DAY)  # once a day
    assert calls == ["https://api.wikimedia.org/feed/v1/wikipedia/ru/featured/2026/11/06"]
    assert get(store, "world_today")["items"][0]["title"] == "Осьминоги"
    assert any(u["url"] == items[0]["url"] for u in gateway.policy()["available_urls"])
    engine = Engine(store, Scripted(), Clock(DAY))
    assert engine.context()["world_today"][0]["kind"] == "featured_article"


def test_compressed_night_sleeps_now_and_wakes_at_once(tmp_path):
    night = {"self_model": "Я после сжатой ночи.", "day_note": "Короткий день."}
    provider = Scripted(
        [write("a"), Decision(kind="sleep", reason="сон", text=json.dumps(night)), write("b")]
    )
    engine = Engine(Store(tmp_path), provider, Clock(DAY), sleep_enabled=True)
    assert engine.step()
    assert engine.sleep_now()
    assert "compressed" in provider.contexts[1]["sleep"]
    context = engine.context()
    assert "sleep" not in context and context["self"]["self_model"] == "Я после сжатой ночи."
    assert get(engine.store, "autobiography")[-1]["night"] == "2026-11-06-ff1"
    assert get(engine.store, "wake_at") is None
    assert engine.step()  # awake right away, daytime actions again


def test_sleep_accepts_important_moments_inside_its_text(tmp_path):
    provider = Scripted([write("важное")])
    engine = Engine(Store(tmp_path), provider, Clock(DAY), sleep_enabled=True)
    assert engine.step()
    target = last_event_id(engine.store, "write")
    night = {"self_model": "Я.", "day_note": "День.", "source_event_ids": [target, 99999]}
    provider.outcomes.append(Decision(kind="sleep", reason="сон", text=json.dumps(night)))
    assert engine.sleep_now()
    assert get(engine.store, "autobiography")[-1]["important_event_ids"] == [target]
