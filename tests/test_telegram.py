from datetime import UTC, datetime, timedelta

import pytest

from app import telegram
from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.network import NetworkDenied, checked_url
from app.storage import Store

OWNER = 33837822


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

    def reply(self, text, context):
        return "ответ на " + text


class Transport:
    def __init__(self, updates=()):
        self.updates = list(updates)
        self.sent = []

    def __call__(self, method, payload, timeout):
        if method == "getUpdates":
            batch, self.updates = self.updates, []
            return {"ok": True, "result": batch}
        if method == "sendMessage":
            self.sent.append((payload["chat_id"], payload["text"]))
        return {"ok": True, "result": True}


def update(uid, user_id, text, chat_type="private"):
    return {
        "update_id": uid,
        "message": {
            "from": {"id": user_id},
            "chat": {"id": user_id, "type": chat_type},
            "text": text,
        },
    }


NOON = datetime(2026, 11, 6, 10, 0, tzinfo=UTC)  # 12:00 local


def message(text="Смотри, что я нашёл"):
    return Decision(kind="send_message", reason="хочу поделиться", text=text)


def test_only_allowed_private_users_get_answers(tmp_path):
    engine = Engine(Store(tmp_path), Scripted(), Clock(NOON), messaging_enabled=True)
    transport = Transport(
        [update(1, 555, "привет"), update(2, OWNER, "привет", "group"), update(3, OWNER, "привет")]
    )
    bridge = telegram.TelegramBridge(engine, "token", {OWNER}, transport=transport)
    bridge.poll_once()
    assert transport.sent == [(OWNER, "ответ на привет")]
    with engine.store.transaction() as db:
        assert engine.store.get(db, "telegram_offset") == 4
        assert engine.store.get(db, "telegram_ignored") == 2


def test_initiative_is_rare_and_waits_for_an_answer(tmp_path):
    clock = Clock(NOON)
    provider = Scripted([message("первое")])
    engine = Engine(Store(tmp_path), provider, clock, messaging_enabled=True)
    transport = Transport([update(1, OWNER, "/start")])
    bridge = telegram.TelegramBridge(engine, "token", {OWNER}, transport=transport)
    bridge.poll_once()
    assert engine.step()
    bridge.flush_outbox()
    assert transport.sent[-1] == (OWNER, "первое")
    clock.time += timedelta(hours=5)
    context = engine.context()
    assert context["contact"]["why_not"] == "your last message is still unanswered"
    assert "send_message" not in context["available_actions"]
    # The visitor answers; after the minimum gap writing first is possible again.
    engine.chat("ответ")
    assert "send_message" in engine.context()["available_actions"]


def test_no_initiative_at_night_or_too_often(tmp_path):
    engine = Engine(Store(tmp_path), Scripted([message()]), Clock(NOON), messaging_enabled=True)
    with engine.store.transaction() as db:
        engine.store.set(db, "telegram_chats", {str(OWNER): OWNER})
    engine.clock.time = datetime(2026, 11, 6, 21, 0, tzinfo=UTC)  # 23:00 local
    assert engine.context()["contact"]["why_not"] == "the visitor is probably asleep"
    with pytest.raises(ValueError):
        engine.step()


def test_messaging_disabled_hides_contact(tmp_path):
    engine = Engine(Store(tmp_path), Scripted(), Clock(NOON))
    assert "contact" not in engine.context()


def test_chunks_split_long_text():
    parts = telegram.chunks("a" * 9000)
    assert [len(p) for p in parts] == [4000, 4000, 1000]
    assert telegram.allowed_ids("33837822, 1;x") == {33837822, 1}


def test_open_web_accepts_any_public_host_but_not_private_ones():
    assert checked_url("https://example.com/a", None)[1] == "example.com"
    with pytest.raises(NetworkDenied):
        checked_url("https://example.com/a", ["ru.wikipedia.org"])
    with pytest.raises(NetworkDenied):
        checked_url("https://printer.local/", None)


class Recording(Scripted):
    def reply(self, text, context):
        self.contexts.append(context)
        return "привет, Андрей"


def test_dialogue_knows_the_owner_and_has_no_action_menu(tmp_path):
    provider = Recording()
    engine = Engine(Store(tmp_path), provider, Clock(NOON), messaging_enabled=True)
    upd = update(1, OWNER, "ты меня узнаёшь?")
    upd["message"]["from"].update(first_name="Andrey", last_name="Yelshyn", username="benbarrett")
    bridge = telegram.TelegramBridge(engine, "t", {OWNER}, owner=OWNER, transport=Transport([upd]))
    bridge.poll_once()
    context = provider.contexts[-1]
    assert "available_actions" not in context and "appraisal_policy" not in context
    assert context["visitor"]["name"] == "Andrey Yelshyn"
    assert context["visitor"]["relation"] == "the person who created and runs this world"
    assert context["visitor"]["channel"] == "telegram"
    assert engine.context()["visitor"]["telegram_username"] == "benbarrett"


def test_dialogue_explains_writing_first_and_marks_own_first_messages(tmp_path):
    provider = Recording([message("Я всё ещё думаю о сцене")])
    engine = Engine(Store(tmp_path), provider, Clock(NOON), messaging_enabled=True)
    with engine.store.transaction() as db:
        engine.store.set(db, "telegram_chats", {str(OWNER): OWNER})
    engine.step()
    engine.clock.time = datetime(2026, 11, 7, 6, 56, tzinfo=UTC)  # 08:56 local, before waking hours
    bridge = telegram.TelegramBridge(
        engine, "t", {OWNER}, owner=OWNER, transport=Transport([update(1, OWNER, "пиши мне")])
    )
    bridge.poll_once()
    context = provider.contexts[-1]
    assert context["contact"]["can_write_first"] is False
    assert "You can write first" in context["contact"]["how_writing_first_works"]
    assert "it passes" in context["contact"]["how_writing_first_works"]
    own = [m for m in context["messages"] if m["text"] == "Я всё ещё думаю о сцене"]
    assert own and own[0]["you_wrote_first"] is True
    replies = [m for m in context["messages"] if m["role"] == "assistant" and m is not own[0]]
    assert all("you_wrote_first" not in m for m in replies)


def test_dialogue_keeps_own_first_question_for_a_day(tmp_path):
    provider = Recording([message("Тебе этот сдвиг кажется главным?")])
    engine = Engine(Store(tmp_path), provider, Clock(NOON), messaging_enabled=True)
    with engine.store.transaction() as db:
        engine.store.set(db, "telegram_chats", {str(OWNER): OWNER})
    engine.step()
    engine.clock.time = NOON + timedelta(hours=4)
    transport = Transport([update(1, OWNER, "а сейчас что делаешь")])
    telegram.TelegramBridge(engine, "t", {OWNER}, owner=OWNER, transport=transport).poll_once()
    assert provider.contexts[-1]["you_asked_first"]["text"] == "Тебе этот сдвиг кажется главным?"
    engine.clock.time = NOON + timedelta(hours=25)
    transport.updates = [update(2, OWNER, "привет")]
    telegram.TelegramBridge(engine, "t", {OWNER}, owner=OWNER, transport=transport).poll_once()
    assert "you_asked_first" not in provider.contexts[-1]


def test_context_hides_caveat_tags_but_keeps_fiction_marks():
    from app import mind

    context = {
        "events": [
            {
                "metadata": '{"epistemic": "validated_artifact_not_perception_or_quality", '
                '"perception": "not_recorded", "quality": "not_assessed", "artifact_id": "a"}'
            },
            {"metadata": '{"epistemic": "fiction"}'},
        ],
        "artifacts": [
            {"epistemic": "generated_svg_not_viewed", "quality": "not_assessed", "id": "x"}
        ],
    }
    mind.plain_records(context)
    assert context["events"][0]["metadata"] == '{"artifact_id": "a"}'
    assert context["events"][1]["metadata"] == '{"epistemic": "fiction"}'
    assert context["artifacts"] == [{"id": "x"}]
