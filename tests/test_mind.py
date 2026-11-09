import json
from datetime import UTC, datetime, timedelta

from app import selfhood
from app.domain import Appraisal, Decision, FakeModelProvider
from app.embeddings import Associations
from app.engine import Engine
from app.network import SEARCH_DAILY_LIMIT, WebGateway
from app.storage import Store

DAY = datetime(2026, 11, 6, 10, 0, tzinfo=UTC)
NIGHT = datetime(2026, 11, 6, 22, 30, tzinfo=UTC)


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


def get(store, key):
    with store.transaction() as db:
        return store.get(db, key)


def write(text, **extra):
    return Decision(kind="write", reason="w", text=text, project_id="p", project_title="P", **extra)


def test_thought_and_expectation_carry_to_next_moment(tmp_path):
    provider = Scripted(
        [
            write(
                "a", thought="Почему осьминоги так умны?", expectation="Запись получится короткой"
            ),
            write("b"),
        ]
    )
    engine = Engine(Store(tmp_path), provider, Clock(DAY))
    assert engine.step()
    assert engine.step()
    second = provider.contexts[1]
    assert second["train_of_thought"][-1]["text"] == "Почему осьминоги так умны?"
    assert second["last_expectation"]["expected"] == "Запись получится короткой"
    # An action without an expectation closes the old one.
    assert engine.context()["last_expectation"] is None


def test_surprise_raises_curiosity(tmp_path):
    engine = Engine(Store(tmp_path), Scripted([write("a")]), Clock(DAY))
    assert engine.step()
    with engine.store.transaction() as db:
        target = db.execute("SELECT max(id) FROM events WHERE kind='write'").fetchone()[0]
        base = selfhood.record_appraisal(
            engine.store,
            db,
            engine.provider.name,
            Appraisal(about_event_id=target, interest=0, pleasure=0),
            DAY,
        )
        calm = engine.store.get(db, "life_state")["signals"]["curiosity"]
        selfhood.record_appraisal(
            engine.store,
            db,
            engine.provider.name,
            Appraisal(about_event_id=target, interest=0, pleasure=0, surprise=1),
            DAY,
        )
        surprised = engine.store.get(db, "life_state")["signals"]["curiosity"]
    assert base is not None and surprised > calm


def test_sleep_keeps_beliefs_dream_and_weekly_reflection(tmp_path):
    clock = Clock(DAY)
    night_text = {
        "self_model": "Я.",
        "day_note": "День.",
        "beliefs": [{"statement": "Повторение утомляет", "confidence": 0.7, "basis": "тетрадь"}],
        "dream": "Осьминог читал мою тетрадь.",
        "week_reflection": "Неделя показала тягу к новому.",
    }
    provider = Scripted(
        [write("a"), Decision(kind="sleep", reason="ночь", text=json.dumps(night_text))]
    )
    engine = Engine(Store(tmp_path), provider, clock, sleep_enabled=True)
    with engine.store.transaction() as db:
        engine.store.set(
            db,
            "autobiography",
            [
                {
                    "night": "2026-10-30",
                    "note": "старое",
                    "written_at": (DAY - timedelta(days=8)).isoformat(),
                }
            ],
        )
    assert engine.step()
    clock.time = NIGHT
    assert engine.step()
    assert "weekly" in provider.contexts[1]["sleep"]
    assert get(engine.store, "beliefs")[0]["statement"] == "Повторение утомляет"
    assert get(engine.store, "weekly_reflections")[-1]["text"].startswith("Неделя")
    context = engine.context()
    assert context["last_dream"]["text"] == "Осьминог читал мою тетрадь."
    assert context["beliefs"][0]["confidence"] == 0.7


def fake_vectors(texts):
    def vector(text):
        return [1.0, 0.0] if "осьминог" in text.lower() else [0.0, 1.0]

    return [vector(t) for t in texts], 10


def test_associations_recall_similar_old_moments(tmp_path):
    store = Store(tmp_path)
    provider = Scripted([write("Осьминог думает щупальцами"), write("Про погоду"), write("x")])
    engine = Engine(store, provider, Clock(DAY))
    assert engine.step() and engine.step()
    memory = Associations(store, provider.name, tmp_path / "assoc.sqlite3", fake_vectors)
    assert memory.index_new() >= 2
    engine.associations = memory
    found = memory.recall("снова про осьминогов", exclude=set())
    with store.transaction() as db:
        octopus = db.execute("SELECT id FROM events WHERE detail LIKE 'Осьминог%'").fetchone()[0]
    assert found[0][0] == octopus
    assert memory.usage_today() > 0


def test_wikipedia_search_is_limited_and_adds_openable_links(tmp_path):
    store = Store(tmp_path)

    def transport(url, address, timeout, max_bytes):
        body = {"query": {"search": [{"title": "Осьминоги", "snippet": "<span>умные</span>"}]}}
        return {"status": 200, "headers": {}, "body": json.dumps(body).encode()}

    gateway = WebGateway(store, resolver=lambda host: ["93.184.216.34"], transport=transport)
    gateway.set_policy(True, ["ru.wikipedia.org"])
    results = gateway.search("осьминоги интеллект")
    assert results[0]["url"].startswith("https://ru.wikipedia.org/wiki/")
    assert results[0]["snippet"] == "умные"
    assert any(r["url"] == results[0]["url"] for r in gateway.policy()["available_urls"])
    for _ in range(SEARCH_DAILY_LIMIT - 1):
        gateway.search("ещё")
    try:
        gateway.search("лишний")
    except Exception as exc:  # noqa: BLE001
        assert "лимит" in str(exc)
    else:
        raise AssertionError("search limit not enforced")


def test_search_action_records_results(tmp_path):
    store = Store(tmp_path)

    class Gateway:
        def policy(self):
            return {"enabled": True, "allowed_hosts": ["ru.wikipedia.org"]}

        def search(self, query):
            return [
                {
                    "title": "Осьминоги",
                    "url": "https://ru.wikipedia.org/wiki/X",
                    "snippet": "s",
                    "lang": "ru",
                }
            ]

    decision = Decision(kind="search_web", reason="интересно", search_query="осьминоги")
    engine = Engine(store, Scripted([decision]), Clock(DAY), fetcher=Gateway())
    assert engine.step()
    event = engine.context()["events"][0]
    assert event["kind"] == "search_web" and "Осьминоги" in event["detail"]


def saturate(store):
    long = "ж" * 2000
    with store.transaction() as db:
        store.set(db, "self_model", {"text": long, "version": 9, "written_at": DAY.isoformat()})
        store.set(
            db,
            "autobiography",
            [
                {
                    "night": f"2026-10-{i:02d}",
                    "note": "н" * 1500,
                    "dream": "с" * 800,
                    "important_event_ids": [],
                    "written_at": (DAY - timedelta(days=30 - i)).isoformat(),
                }
                for i in range(1, 30)
            ],
        )
        store.set(
            db,
            "beliefs",
            [{"statement": "у" * 200, "confidence": 0.5, "basis": "о" * 200} for _ in range(12)],
        )
        store.set(db, "weekly_reflections", [{"at": DAY.isoformat(), "text": "р" * 1500}])
        store.set(db, "visitor_notes", {"text": "в" * 1000, "written_at": DAY.isoformat()})
        store.set(
            db,
            "thoughts",
            [{"at": DAY.isoformat(), "while": "write", "text": "м" * 500} for _ in range(20)],
        )
        store.set(
            db,
            "open_expectation",
            {"expected": "е" * 300, "action": "write", "result_event_id": 1, "at": DAY.isoformat()},
        )
        store.set(
            db,
            "appraisals",
            [
                {
                    "event_id": i,
                    "subject": f"project:p{i}",
                    "label": "л" * 80,
                    "interest": 0.5,
                    "pleasure": 0.5,
                    "note": "з" * 300,
                    "surprise": 0.2,
                    "at": DAY.isoformat(),
                }
                for i in range(1, 120)
            ],
        )
        store.set(
            db,
            "desk",
            [{"note": "д" * 300, "since": DAY.isoformat()} for _ in range(5)],
        )
        store.set(
            db,
            "anthology",
            [
                {"text": f"{i}" + "а" * 1500, "why": "п" * 300, "from": [1], "at": DAY.isoformat()}
                for i in range(300)
            ],
        )
        store.set(
            db,
            "letters",
            [
                {
                    "text": "ш" * 3000,
                    "written_at": (DAY - timedelta(days=9, minutes=i)).isoformat(),
                    "open_at": (DAY - timedelta(days=1)).isoformat(),
                }
                for i in range(5)
            ],
        )
        store.set(
            db,
            "reminders",
            [
                {
                    "text": "н" * 200,
                    "set_at": (DAY - timedelta(hours=5, minutes=i)).isoformat(),
                    "due_at": (DAY - timedelta(hours=1)).isoformat(),
                    "when_visitor_writes": False,
                    "shown": 0,
                }
                for i in range(30)
            ],
        )
        store.set(
            db,
            "memory_notes",
            {str(i): [{"note": "к" * 300, "at": DAY.isoformat()}] * 5 for i in range(1, 200)},
        )
        store.set(
            db,
            "world_today",
            {
                "date": "2026-11-06",
                "items": [
                    {"kind": "news", "title": "з" * 120, "text": "т" * 220, "url": "https://x"}
                    for _ in range(6)
                ],
            },
        )
        store.set(db, "open_questions", ["в" * 160] * 8)
        store.set(db, "lessons", ["у" * 160] * 8)
        store.set(
            db,
            "preferences",
            {
                f"project:p{i}": {
                    "label": "л" * 80,
                    "n": 3,
                    "interest": 1.0,
                    "pleasure": 1.0,
                    "last_note": "з" * 300,
                }
                for i in range(300)
            },
        )


def test_saturated_mind_still_fits_day_and_night(tmp_path):
    from app.engine import CONTEXT_BYTES

    clock = Clock(DAY)
    provider = Scripted(
        [write("п" * 9000)] + [write(f"запись {i} " + "т" * 5000) for i in range(30)]
    )
    engine = Engine(Store(tmp_path), provider, clock, sleep_enabled=True, messaging_enabled=True)
    for _ in range(31):
        assert engine.step()
    saturate(engine.store)
    for moment in (DAY, NIGHT):
        clock.time = moment
        context = engine.context()
        size = len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode())
        assert size <= CONTEXT_BYTES
        assert context["self"]["self_model"]
    assert "sleep" in context


def test_sleep_review_includes_todays_conversation(tmp_path):
    clock = Clock(DAY)
    provider = Scripted(
        [
            Decision(
                kind="sleep",
                reason="ночь",
                text=json.dumps(
                    {"self_model": "Я.", "day_note": "День.", "about_visitor": "Андрей любит горы."}
                ),
            )
        ]
    )
    provider.reply = lambda text, context: "запомню"
    engine = Engine(Store(tmp_path), provider, clock, sleep_enabled=True)
    engine.chat("я люблю горы")
    assert "how_your_memory_works" in engine.dialogue_context("x", None, "web")
    clock.time = NIGHT
    assert engine.step()
    review = provider.contexts[0]["sleep"]["day_review"]["conversation_today"]
    assert any("я люблю горы" in line for line in review)
    assert engine.context()["visitor"]["your_notes"] == "Андрей любит горы."
