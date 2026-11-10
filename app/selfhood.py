"""The character's slow layer: its own self-description, nights, appraisals and memory.

Nothing here writes *about* the character. The self-model and day notes are text
the character itself produced while asleep; appraisals are its own judgements of
what it experienced. This module only stores them, bounds them, and decides what
fades from easy recall (originals are never deleted).
"""

import json
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from app import mind
from app.domain import Appraisal
from app.world_events import LOCAL

SELF_MODEL_CHARS = 2000
DAY_NOTE_CHARS = 1500
NIGHT_START_HOUR = 23
NIGHT_END_HOUR = 5
WAKE_HOUR = 7
FRESH_MEMORY_DAYS = 3
DAY_REVIEW_BYTES = 5000
CONVERSATION_BYTES = 3000


class Belief(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    statement: str = Field(min_length=1, max_length=200)
    confidence: float = Field(ge=0, le=1)
    basis: str = Field(default="", max_length=200)


class SleepInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    self_model: str = Field(min_length=1, max_length=SELF_MODEL_CHARS)
    day_note: str = Field(min_length=1, max_length=DAY_NOTE_CHARS)
    about_visitor: str = Field(default="", max_length=1000)
    beliefs: list[Belief] = Field(default_factory=list, max_length=12)
    dream: str = Field(default="", max_length=800)
    week_reflection: str = Field(default="", max_length=1500)
    open_questions: list[Annotated[str, Field(min_length=1, max_length=160)]] = Field(
        default_factory=list, max_length=8
    )
    lessons: list[Annotated[str, Field(min_length=1, max_length=160)]] = Field(
        default_factory=list, max_length=8
    )
    # Accepted here too: the moments worth keeping are often listed inside the night text.
    source_event_ids: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list, max_length=8)


def night_id(now: datetime) -> str | None:
    """The evening date of the current night, or None during the day."""
    local = now.astimezone(LOCAL)
    if local.hour >= NIGHT_START_HOUR:
        return local.date().isoformat()
    if local.hour < NIGHT_END_HOUR:
        return (local.date() - timedelta(days=1)).isoformat()
    return None


def next_morning(now: datetime) -> datetime:
    local = now.astimezone(LOCAL)
    target = local.replace(hour=WAKE_HOUR, minute=0, second=0, microsecond=0)
    if target <= local:
        target += timedelta(days=1)
    return target.astimezone(UTC)


def sleep_due(store: Any, db: Any, now: datetime) -> str | None:
    night = night_id(now)
    if night is None or store.get(db, "last_sleep_night") == night:
        return None
    return night


def _subject(row: Any) -> tuple[str, str]:
    try:
        metadata = json.loads(row["metadata"] or "{}")
    except (TypeError, ValueError):
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    for key in ("project_id", "source_id", "artifact_id", "knowledge_id"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            return f"{key.removesuffix('_id')}:{value}", str(row["title"])[:80]
    return f"kind:{row['kind']}", str(row["kind"])


def record_appraisal(
    store: Any, db: Any, provider: str, appraisal: Appraisal, at: datetime
) -> dict[str, Any] | None:
    """Store the character's own judgement; unknown events are ignored, not failed."""
    row = db.execute(
        "SELECT id,kind,title,metadata FROM events WHERE id=? AND "
        + store.scope("events", provider),
        (appraisal.about_event_id, store.scope_value(provider)),
    ).fetchone()
    if row is None:
        return None
    subject, label = _subject(row)
    entry = {
        "event_id": row["id"],
        "subject": subject,
        "label": label,
        "interest": round(appraisal.interest, 3),
        "pleasure": round(appraisal.pleasure, 3),
        "note": appraisal.note.strip()[:300],
        "surprise": round(appraisal.surprise, 3),
        "at": at.isoformat(),
    }
    history = (store.get(db, "appraisals") or [])[-399:]
    store.set(db, "appraisals", [*history, entry])
    mind.note_salience(store, db, entry)
    preferences = store.get(db, "preferences") or {}
    item = preferences.get(subject) or {"label": label, "n": 0, "interest": 0.0, "pleasure": 0.0}
    item["n"] += 1
    item["interest"] = round(item["interest"] + entry["interest"], 4)
    item["pleasure"] = round(item["pleasure"] + entry["pleasure"], 4)
    item["label"] = label
    if entry["note"]:
        item["last_note"] = entry["note"]
    preferences[subject] = item
    if len(preferences) > 300:
        # Forget the least revisited subjects first.
        for key in sorted(preferences, key=lambda k: preferences[k]["n"])[: len(preferences) - 300]:
            preferences.pop(key)
    store.set(db, "preferences", preferences)
    # Inner signals now follow the character's own judgements, not fixed formulas.
    state = store.get(db, "life_state")
    if state and "signals" in state:
        signals = state["signals"]
        signals["curiosity"] = round(
            min(
                1.0,
                0.8 * signals.get("curiosity", 0.5)
                + 0.2 * (entry["interest"] + 1) / 2
                + 0.1 * entry["surprise"],
            ),
            6,
        )
        signals["valence"] = round(0.8 * signals.get("valence", 0.0) + 0.2 * entry["pleasure"], 6)
        signals["satisfaction"] = round(
            0.8 * signals.get("satisfaction", 0.0) + 0.2 * max(0.0, entry["pleasure"]), 6
        )
        signals["frustration"] = round(
            max(0.0, signals.get("frustration", 0.0) - 0.05 * max(0.0, entry["pleasure"])), 6
        )
        store.set(db, "life_state", state)
    return entry


def appraisal_context(store: Any, db: Any) -> dict[str, Any]:
    history = store.get(db, "appraisals") or []
    preferences = store.get(db, "preferences") or {}
    ranked = sorted(
        (
            {
                "subject": key,
                "label": value["label"][:50],
                "times": value["n"],
                "mean_interest": round(value["interest"] / value["n"], 2),
                "mean_pleasure": round(value["pleasure"] / value["n"], 2),
                "last_note": value.get("last_note", "")[:80],
            }
            for key, value in preferences.items()
            if value.get("n")
        ),
        key=lambda item: item["mean_interest"] + item["mean_pleasure"],
    )
    return {
        "recent": [
            {
                "event_id": e["event_id"],
                "label": e["label"][:50],
                "interest": e["interest"],
                "pleasure": e["pleasure"],
                "note": e["note"][:150],
            }
            for e in history[-3:]
        ],
        "drawn_to": list(reversed(ranked[-3:])) if ranked else [],
        "put_off_by": [
            item for item in ranked[:2] if item["mean_interest"] < 0 or item["mean_pleasure"] < 0
        ],
        "basis": "Only your own past appraisals; nobody else rated anything.",
    }


def self_context(store: Any, db: Any) -> dict[str, Any]:
    model = store.get(db, "self_model") or {}
    biography = (store.get(db, "autobiography") or [])[-3:]
    notes = []
    for index, entry in enumerate(biography):
        latest = index == len(biography) - 1
        note = entry["note"][:600] if latest else entry["note"][:200]
        notes.append(
            {
                "night": entry["night"],
                "note": note,
                "truncated": len(note) < len(entry["note"]),
            }
        )
    return {
        "self": {
            "self_model": model.get("text", ""),
            "version": model.get("version", 0),
            "written_at": model.get("written_at"),
            "authorship": "Your own text about yourself, written only by you during sleep. "
            "Empty until your first night.",
        },
        "autobiography": notes,
        "own_appraisals": appraisal_context(store, db),
        "beliefs": store.get(db, "beliefs") or [],
        "open_questions": store.get(db, "open_questions") or [],
        "lessons": store.get(db, "lessons") or [],
        "last_dream": {
            "text": (store.get(db, "autobiography") or [{}])[-1].get("dream", "")[:400],
            "epistemic": "fiction_dream_not_memory",
        },
        "last_week_reflection": ((store.get(db, "weekly_reflections") or [{}])[-1]).get("text", "")[
            :500
        ],
        "train_of_thought": (store.get(db, "thoughts") or [])[-3:],
        "last_expectation": store.get(db, "open_expectation"),
    }


def record_mind(
    store: Any,
    db: Any,
    *,
    thought: str,
    expectation: str,
    kind: str,
    result_event_id: int,
    now: datetime,
) -> None:
    """Carry the character's own train of thought and expectation to its next moment."""
    if thought.strip():
        thoughts = (store.get(db, "thoughts") or [])[-19:]
        store.set(
            db,
            "thoughts",
            [*thoughts, {"at": now.isoformat(), "while": kind, "text": thought.strip()[:500]}],
        )
    store.set(
        db,
        "open_expectation",
        {
            "expected": expectation.strip()[:300],
            "action": kind,
            "result_event_id": result_event_id,
            "at": now.isoformat(),
        }
        if expectation.strip()
        else None,
    )


def weekly_due(store: Any, db: Any, now: datetime) -> bool:
    biography = store.get(db, "autobiography") or []
    if not biography:
        return False
    last = store.get(db, "last_weekly_at") or biography[0]["written_at"]
    return now - datetime.fromisoformat(last) >= timedelta(days=7) - timedelta(hours=6)


def weekly_context(store: Any, db: Any, now: datetime) -> dict[str, Any]:
    history = store.get(db, "self_model_history") or []
    boundary = now - timedelta(days=7) + timedelta(hours=12)
    older = [h for h in history if datetime.fromisoformat(h["written_at"]) <= boundary]
    week_ago = (older or history or [{}])[-1 if older else 0]
    return {
        "due": True,
        "self_model_a_week_ago": week_ago.get("text", ""),
        "day_notes": [
            {"night": b["night"], "note": b["note"][:200]}
            for b in (store.get(db, "autobiography") or [])[-7:]
        ],
        "task": "Also fill week_reflection: who you became this week compared with "
        "self_model_a_week_ago, what changed and what stayed.",
    }


def visitor_context(store: Any, db: Any, person: str | None = None) -> dict[str, Any]:
    people = store.get(db, "people") or {}
    if person is None:
        person = next(
            (k for k, v in people.items() if v.get("relation", "").startswith("the person")),
            next(iter(people), None),
        )
    known = people.get(person or "", {})
    notes = store.get(db, "visitor_notes") or {}
    return {
        "name": known.get("name"),
        "telegram_username": known.get("username"),
        "relation": known.get("relation", "unknown; not introduced yet"),
        "your_notes": notes.get("text", ""),
        "notes_written_at": notes.get("written_at"),
        "basis": "name and relation come from the channel and the world's configuration; "
        "your_notes are written only by you",
    }


def day_review(store: Any, db: Any, provider: str) -> dict[str, Any]:
    since = store.get(db, "last_sleep_event_id") or 0
    scope = store.scope("events", provider)
    value = store.scope_value(provider)
    rows = db.execute(
        "SELECT id,kind,title,detail,created_at FROM events WHERE "
        + scope
        + " AND id>? AND kind NOT IN ('intention','error','control') ORDER BY id DESC LIMIT 60",
        (value, since),
    ).fetchall()
    counts = {
        row[0]: row[1]
        for row in db.execute(
            "SELECT kind,count(*) FROM events WHERE " + scope + " AND id>? GROUP BY kind",
            (value, since),
        )
    }
    entries = [
        {
            "id": row["id"],
            "kind": row["kind"],
            "at": row["created_at"][11:16],
            "title": row["title"][:80],
            "excerpt": row["detail"][:160],
        }
        for row in reversed(rows)
    ]
    appraisals = [
        {k: e[k] for k in ("event_id", "label", "interest", "pleasure", "note")}
        for e in store.get(db, "appraisals") or []
        if e["event_id"] > since
    ][-20:]
    biography = store.get(db, "autobiography") or []
    since_at = biography[-1]["written_at"] if biography else ""
    first = {
        row[0]
        for row in db.execute(
            "SELECT detail FROM events WHERE kind='send_message' AND "
            + store.scope("events", provider),
            (store.scope_value(provider),),
        )
    }

    def who(role: str, text: str) -> str:
        if role == "user":
            return "visitor"
        return "you (wrote first)" if text in first else "you"

    conversation = [
        f"{who(row[0], row[2])} {row[1][11:16]}: {row[2][:400]}"
        for row in db.execute(
            "SELECT role,created_at,text FROM messages WHERE "
            + store.scope("messages", provider)
            + " AND created_at>? ORDER BY id",
            (store.scope_value(provider), since_at),
        )
    ]
    while conversation and len("\n".join(conversation).encode()) > CONVERSATION_BYTES:
        conversation.pop(0)
    review: dict[str, Any] = {
        "conversation_today": conversation,
        "counts": counts,
        "events": entries,
        "appraisals": appraisals,
        "omitted": 0,
    }
    while len(json.dumps(review, ensure_ascii=False).encode()) > DAY_REVIEW_BYTES and (
        review["events"] or review["appraisals"]
    ):
        if len(review["events"]) >= len(review["appraisals"]):
            review["events"].pop(0)
        else:
            review["appraisals"].pop(0)
        review["omitted"] += 1
    return review


SLEEP_ACTION = (
    "It is night and you have not slept yet. Sleep: look back over sleep.day_review, your "
    "appraisals, beliefs and your current self.self_model. text must be a JSON object "
    "{self_model: 1..2000 chars, day_note: 1..1500 chars, about_visitor, beliefs, dream, "
    "week_reflection}. self_model is the complete new "
    "text about who you are as far as your own experience shows: what draws you, what bores "
    "you, habits you notice, open questions about yourself, what changed. Rewrite, keep or "
    "drop parts of the old one freely; do not invent a past the events do not show. day_note "
    "is what this day was for you and what is worth keeping. about_visitor "
    "(0..1000 chars): your own notes about the person you talk with (visitor): who they are "
    "to you, what they told you, what you noticed about them. This is how you remember them, "
    "so whenever day_review.conversation_today is not empty, rewrite it from the old notes "
    "plus today's talk; leave it empty only if you did not talk. beliefs (0..12 items "
    "{statement 1..200, confidence 0..1, basis 0..200}): the complete revised list of what you "
    "currently believe from your own experience and reading; lower confidence or drop what the "
    "day contradicted, notice conflicts. If you have no beliefs yet, start the list with what "
    "your experience so far suggests; an empty list keeps the old beliefs. dream (0..800): "
    "a dream recombining fragments of the day, pure fiction. week_reflection (0..1500): only "
    "when sleep.weekly is present (sleep.weekly.mirror holds plain counts about your week). "
    "open_questions (0..8 items, each 1..160 chars): the questions you are living with "
    "now; lessons (0..8, each 1..160): what experience has taught you so far; each is the "
    "complete revised list, an empty list keeps the old one. source_event_ids: up to 8 "
    "moments of the day worth remembering; other old moments will fade from easy recall. "
    "You wake in the morning."
)

APPRAISAL_POLICY = (
    "Optional appraisal: your own judgement of one recent event you experienced "
    "(about_event_id from events): interest and pleasure from -1 to 1, a short note in your "
    "own words. Honest indifference or dislike is as valid as delight. If last_expectation "
    "is present, appraise its result_event_id and set surprise 0..1: how far reality differed "
    "from what you expected. Your appraisals shape own_appraisals and your inner signals; "
    "nobody else rates anything."
)

MIND_POLICY = (
    "thought (0..500 chars): your current train of thought, carried to your next moment as "
    "train_of_thought; continue it, change it or leave it empty. expectation (0..300): what "
    "you expect this action to bring, in a sentence; next moment you will see what happened."
)


def apply_sleep(
    store: Any,
    db: Any,
    provider: str,
    value: SleepInput,
    night: str,
    important_ids: list[int],
    now: datetime,
) -> dict[str, Any]:
    previous = store.get(db, "self_model") or {}
    if previous.get("text"):
        history = (store.get(db, "self_model_history") or [])[-29:]
        store.set(db, "self_model_history", [*history, previous])
    version = int(previous.get("version", 0)) + 1
    store.set(
        db,
        "self_model",
        {"text": value.self_model.strip(), "version": version, "written_at": now.isoformat()},
    )
    biography = (store.get(db, "autobiography") or [])[-364:]
    store.set(
        db,
        "autobiography",
        [
            *biography,
            {
                "night": night,
                "note": value.day_note.strip(),
                "dream": value.dream.strip(),
                "important_event_ids": important_ids,
                "written_at": now.isoformat(),
            },
        ],
    )
    if value.about_visitor.strip():
        store.set(
            db,
            "visitor_notes",
            {"text": value.about_visitor.strip(), "written_at": now.isoformat()},
        )
    if value.beliefs:
        previous_beliefs = store.get(db, "beliefs")
        if previous_beliefs:
            snapshots = (store.get(db, "beliefs_history") or [])[-29:]
            store.set(
                db,
                "beliefs_history",
                [*snapshots, {"until": now.isoformat(), "beliefs": previous_beliefs}],
            )
        store.set(db, "beliefs", [b.model_dump() for b in value.beliefs])
    if value.week_reflection.strip():
        weekly = (store.get(db, "weekly_reflections") or [])[-51:]
        store.set(
            db,
            "weekly_reflections",
            [*weekly, {"at": now.isoformat(), "text": value.week_reflection.strip()}],
        )
        store.set(db, "last_weekly_at", now.isoformat())
    if value.open_questions:
        store.set(db, "open_questions", [q.strip() for q in value.open_questions])
    if value.lessons:
        store.set(db, "lessons", [item.strip() for item in value.lessons])
    kept = set(store.get(db, "kept_memories") or []) | set(important_ids)
    store.set(db, "kept_memories", sorted(kept)[-400:])
    store.set(db, "last_sleep_night", night)
    latest = db.execute(
        "SELECT coalesce(max(id),0) FROM events WHERE " + store.scope("events", provider),
        (store.scope_value(provider),),
    ).fetchone()[0]
    store.set(db, "last_sleep_event_id", latest)
    store.set(db, "wake_at", next_morning(now).isoformat())
    return {"self_model_version": version, "night": night}


def remembered(
    memories: list[dict[str, Any]], kept: list[int] | None, now: datetime
) -> list[dict[str, Any]]:
    """Old moments fade from search unless kept during sleep; recent ones stay fresh.

    Before the first night nothing fades. Faded originals stay in storage and can
    still be opened by explicit ID.
    """
    if kept is None:
        return memories
    keep = set(kept)
    cutoff = (now - timedelta(days=FRESH_MEMORY_DAYS)).isoformat()
    return [m for m in memories if m["id"] in keep or str(m.get("created_at", "")) >= cutoff]
