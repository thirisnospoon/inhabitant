"""The character's working mind: habituation, time sense, mood, desk, anthology,
reminders, letters, reconsolidated memories, salience and the weekly mirror.

Everything here either stores what the character itself chose (desk, anthology,
reminders, letters, memory notes) or computes plain facts from its own history
(familiarity, time, mood, mirror). Nothing assigns traits or invents events.
"""

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.world_events import LOCAL

DESK_ITEMS = 5
DESK_NOTE_CHARS = 300
ANTHOLOGY_LIMIT = 300
REMINDER_LIMIT = 30
LETTER_LIMIT = 100
WANDER_DAILY_LIMIT = 24
WANDER_GAP_MINUTES = 30
SALIENT_LIMIT = 400


class DeskChange(BaseModel):
    """Keep something in view, or put it away (unpin_index is 1-based)."""

    model_config = ConfigDict(extra="forbid", strict=True)
    pin_event_id: int = Field(default=0, ge=0)
    pin_note: str = Field(default="", max_length=DESK_NOTE_CHARS)
    unpin_index: int = Field(default=0, ge=0, le=DESK_ITEMS)


class MemoryNote(BaseModel):
    """A later view added to an old moment; the original stays unchanged."""

    model_config = ConfigDict(extra="forbid", strict=True)
    event_id: int = Field(gt=0)
    note: str = Field(min_length=1, max_length=300)


def _ts(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _ago(now: datetime, value: str | None) -> str | None:
    if not value:
        return None
    seconds = max(0, int((now - _ts(value)).total_seconds()))
    if seconds < 3600:
        return f"{seconds // 60} мин"
    if seconds < 86400 * 2:
        return f"{seconds // 3600} ч"
    return f"{seconds // 86400} дн"


# ------------------------------------------------------------- 1, 13 familiarity


def reading_history(store: Any, db: Any, provider: str) -> dict[str, dict[str, Any]]:
    """Per source: how often and how far it was read (bookmark = furthest point)."""
    history: dict[str, dict[str, Any]] = {}
    for row in db.execute(
        "SELECT created_at, metadata FROM events WHERE "
        + store.scope("events", provider)
        + " AND kind='read_source' ORDER BY id",
        (store.scope_value(provider),),
    ):
        try:
            metadata = json.loads(row[1])
        except (TypeError, ValueError):
            continue
        source = metadata.get("source_id")
        if not isinstance(source, str):
            continue
        item = history.setdefault(source, {"opens": [], "furthest": 0, "last_end": 0})
        item["opens"].append(row[0])
        end = int(metadata.get("offset", 0)) + int(metadata.get("length", 0))
        item["furthest"] = max(item["furthest"], end)
        item["last_end"] = end
    return history


def reading_state(
    library: list[dict[str, Any]], history: dict[str, dict[str, Any]], now: datetime
) -> list[dict[str, Any]]:
    """How each library source has been read so far; kept apart from the stable list."""
    day_ago = (now - timedelta(days=1)).isoformat()
    state = []
    for source in library:
        seen = history.get(source["id"])
        length = int(source.get("length") or 0)
        if not seen:
            state.append({"source_id": source["id"], "opened_times": 0})
            continue
        opens = seen["opens"]
        recent = sum(1 for at in opens if at >= day_ago)
        item = {
            "source_id": source["id"],
            "opened_times": len(opens),
            "opened_last_24h": recent,
            "last_opened": (_ago(now, opens[-1]) or "") + " назад",
            "bookmark_offset": seen["last_end"] if seen["last_end"] < length else 0,
            "read_percent": round(100 * min(seen["furthest"], length) / length) if length else 0,
        }
        if recent >= 3 or len(opens) >= 8:
            item["familiarity"] = (
                "very familiar: you keep coming back to it; its opening will hardly surprise you"
            )
        state.append(item)
    return state


# ------------------------------------------------------------------ 2 time sense


def time_sense(store: Any, db: Any, provider: str, now: datetime) -> dict[str, Any]:
    scope, value = store.scope("events", provider), store.scope_value(provider)
    first = db.execute("SELECT min(created_at) FROM events WHERE " + scope, (value,)).fetchone()[0]
    visitor = db.execute(
        "SELECT max(created_at) FROM messages WHERE role='user' AND "
        + store.scope("messages", provider),
        (store.scope_value(provider),),
    ).fetchone()[0]
    new_thing = db.execute(
        "SELECT max(created_at) FROM events WHERE "
        + scope
        + " AND kind IN ('fetch_source','search_web','create_svg','create_midi','write_letter')",
        (value,),
    ).fetchone()[0]
    return {
        "you_exist_for": _ago(now, first),
        "visitor_last_wrote": _ago(now, visitor) or "never",
        "last_brought_in_something_new": _ago(now, new_thing) or "never",
        "local_date": now.astimezone(LOCAL).date().isoformat(),
    }


# ------------------------------------------------------------------- 7 mood


def affect(store: Any, db: Any, now: datetime) -> dict[str, Any]:
    history = store.get(db, "appraisals") or []

    def mean(entries: list[dict[str, Any]], key: str) -> float | None:
        return round(sum(e[key] for e in entries) / len(entries), 2) if entries else None

    today = [e for e in history if _ts(e["at"]) >= now - timedelta(hours=16)]
    week = [e for e in history if _ts(e["at"]) >= now - timedelta(days=7)]
    last = history[-1] if history else None
    return {
        "moment": {"interest": last["interest"], "pleasure": last["pleasure"]} if last else None,
        "mood_today": {
            "interest": mean(today, "interest"),
            "pleasure": mean(today, "pleasure"),
            "from_appraisals": len(today),
        },
        "temper_this_week": {
            "interest": mean(week, "interest"),
            "pleasure": mean(week, "pleasure"),
            "from_appraisals": len(week),
        },
        "basis": "averages of your own appraisals at three time scales",
    }


# ---------------------------------------------------------- 8 emotional memory


def note_salience(store: Any, db: Any, entry: dict[str, Any]) -> None:
    strong = (
        abs(entry["pleasure"]) >= 0.6
        or entry["interest"] >= 0.7
        or entry["interest"] <= -0.6
        or entry.get("surprise", 0) >= 0.6
    )
    if strong:
        salient = set(store.get(db, "salient_memories") or [])
        salient.add(entry["event_id"])
        store.set(db, "salient_memories", sorted(salient)[-SALIENT_LIMIT:])


def protected_memories(store: Any, db: Any) -> list[int] | None:
    """Moments that do not fade: chosen in sleep or strongly felt."""
    kept = store.get(db, "kept_memories")
    salient = store.get(db, "salient_memories") or []
    if kept is None and not salient:
        return None
    return sorted(set(kept or []) | set(salient))


# ------------------------------------------------------------------- 10 desk


def apply_desk(store: Any, db: Any, provider: str, change: DeskChange, now: datetime) -> None:
    desk = store.get(db, "desk") or []
    if change.unpin_index and change.unpin_index <= len(desk):
        desk.pop(change.unpin_index - 1)
    if change.pin_event_id:
        row = db.execute(
            "SELECT id,title,detail FROM events WHERE id=? AND " + store.scope("events", provider),
            (change.pin_event_id, store.scope_value(provider)),
        ).fetchone()
        if row is not None and all(item.get("event_id") != row["id"] for item in desk):
            desk.append(
                {
                    "event_id": row["id"],
                    "title": row["title"][:80],
                    "excerpt": row["detail"][:DESK_NOTE_CHARS],
                    "since": now.isoformat(),
                }
            )
    if change.pin_note.strip():
        desk.append({"note": change.pin_note.strip(), "since": now.isoformat()})
    store.set(db, "desk", desk[-DESK_ITEMS:])


# -------------------------------------------------------------- 11 anthology


def keep_fragment(
    store: Any, db: Any, text: str, why: str, origin_ids: list[int], now: datetime
) -> int:
    anthology = store.get(db, "anthology") or []
    if any(item["text"] == text for item in anthology):
        raise ValueError("This fragment is already in the anthology")
    anthology.append({"text": text, "why": why[:300], "from": origin_ids, "at": now.isoformat()})
    store.set(db, "anthology", anthology[-ANTHOLOGY_LIMIT:])
    return len(anthology)


def anthology_view(store: Any, db: Any, now: datetime) -> dict[str, Any]:
    anthology = store.get(db, "anthology") or []
    if not anthology:
        return {"size": 0, "leafed_through": []}
    # Leaf through two entries, changing every few hours, like opening a notebook.
    seed = int(hashlib.sha256(now.strftime("%Y-%m-%d-%H")[:-1].encode()).hexdigest(), 16)
    picks = {anthology[-1]["text"]: anthology[-1]}
    if len(anthology) > 1:
        other = anthology[seed % (len(anthology) - 1)]
        picks[other["text"]] = other
    return {
        "size": len(anthology),
        "leafed_through": [
            {"text": item["text"][:300], "why": item["why"][:100]} for item in picks.values()
        ],
    }


# -------------------------------------------------------------- 9 reminders


def add_reminder(store: Any, db: Any, text: str, after_hours: int, now: datetime) -> None:
    reminders = store.get(db, "reminders") or []
    reminders.append(
        {
            "text": text.strip()[:200],
            "set_at": now.isoformat(),
            "due_at": (now + timedelta(hours=after_hours)).isoformat() if after_hours else None,
            "when_visitor_writes": after_hours == 0,
            "shown": 0,
        }
    )
    store.set(db, "reminders", reminders[-REMINDER_LIMIT:])


def due_reminders(
    store: Any, db: Any, now: datetime, *, visitor_present: bool
) -> list[dict[str, Any]]:
    """Reminders whose time has come. Reading them changes nothing."""
    due = []
    for item in store.get(db, "reminders") or []:
        ready = (item["due_at"] and _ts(item["due_at"]) <= now) or (
            visitor_present and item["when_visitor_writes"]
        )
        if ready:
            due.append(
                {
                    "id": item["set_at"],
                    "text": item["text"],
                    "set": (_ago(now, item["set_at"]) or "") + " назад",
                }
            )
    return due[:3]


def reminders_seen(store: Any, db: Any, shown: list[dict[str, Any]]) -> None:
    """A reminder seen in a lived moment counts; after two sightings it is let go."""
    ids = {item["id"] for item in shown}
    if not ids:
        return
    kept = []
    for item in store.get(db, "reminders") or []:
        if item["set_at"] in ids:
            item["shown"] += 1
        if item["shown"] < 2:
            kept.append(item)
    store.set(db, "reminders", kept)


# ---------------------------------------------------------------- 16 letters


def write_letter(store: Any, db: Any, text: str, days: int, now: datetime) -> str:
    letters = store.get(db, "letters") or []
    open_at = now + timedelta(days=days)
    letters.append(
        {"text": text.strip(), "written_at": now.isoformat(), "open_at": open_at.isoformat()}
    )
    store.set(db, "letters", letters[-LETTER_LIMIT:])
    return open_at.astimezone(LOCAL).date().isoformat()


def letters_context(store: Any, db: Any, now: datetime) -> dict[str, Any]:
    """A letter whose time has come; it counts as opened once a moment is lived with it."""
    letters = store.get(db, "letters") or []
    arrived = [
        item for item in letters if not item.get("opened_at") and _ts(item["open_at"]) <= now
    ][:1]
    return {
        "sealed_waiting": sum(1 for item in letters if not item.get("opened_at")) - len(arrived),
        "arrived": [
            {
                "id": item["written_at"],
                "written": (_ago(now, item["written_at"]) or "") + " назад",
                "from_you_then": item["text"][:1000],
            }
            for item in arrived
        ],
    }


def letters_opened(store: Any, db: Any, arrived: list[dict[str, Any]], now: datetime) -> None:
    ids = {item["id"] for item in arrived}
    if not ids:
        return
    letters = store.get(db, "letters") or []
    for item in letters:
        if item["written_at"] in ids:
            item["opened_at"] = now.isoformat()
    store.set(db, "letters", letters)


# --------------------------------------------------------- 14 reconsolidation


def add_memory_note(store: Any, db: Any, provider: str, note: MemoryNote, now: datetime) -> bool:
    exists = db.execute(
        "SELECT 1 FROM events WHERE id=? AND " + store.scope("events", provider),
        (note.event_id, store.scope_value(provider)),
    ).fetchone()
    if exists is None:
        return False
    notes = store.get(db, "memory_notes") or {}
    entries = notes.get(str(note.event_id), [])[-4:]
    notes[str(note.event_id)] = [*entries, {"note": note.note.strip(), "at": now.isoformat()}]
    if len(notes) > 1000:
        for key in sorted(notes, key=lambda k: notes[k][-1]["at"])[: len(notes) - 1000]:
            notes.pop(key)
    store.set(db, "memory_notes", notes)
    return True


def attach_memory_notes(store: Any, db: Any, items: list[dict[str, Any]]) -> None:
    notes = store.get(db, "memory_notes") or {}
    for item in items:
        later = notes.get(str(item.get("id")))
        if later:
            item["your_later_note"] = later[-1]["note"][:150]


# -------------------------------------------------------------- 15 mirror


def mirror(store: Any, db: Any, provider: str, now: datetime) -> dict[str, Any]:
    """Plain facts about the past week, computed from records, not judged."""
    since = (now - timedelta(days=7)).isoformat()
    rows = db.execute(
        "SELECT kind, created_at, metadata FROM events WHERE "
        + store.scope("events", provider)
        + " AND created_at>=? AND kind NOT IN ('intention','error','control')",
        (store.scope_value(provider), since),
    ).fetchall()
    by_part: dict[str, Counter[str]] = {}
    projects: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    for kind, created, raw in rows:
        hour = _ts(created).astimezone(LOCAL).hour
        part = (
            "утро" if 5 <= hour < 11 else "день" if hour < 17 else "вечер" if hour < 23 else "ночь"
        )
        by_part.setdefault(part, Counter())[kind] += 1
        try:
            metadata = json.loads(raw)
        except (TypeError, ValueError):
            metadata = {}
        if metadata.get("project_id"):
            projects[metadata["project_id"]] += 1
        if kind == "read_source" and metadata.get("source_id"):
            sources[metadata["source_id"]] += 1
    stale = [
        row[0]
        for row in db.execute(
            "SELECT title FROM projects WHERE status='active' AND updated_at<? AND "
            + store.scope("projects", provider),
            ((now - timedelta(days=3)).isoformat(), store.scope_value(provider)),
        )
    ][:5]
    appraisals = [e for e in store.get(db, "appraisals") or [] if e["at"] >= since]
    surprises = [e.get("surprise", 0) for e in appraisals]
    return {
        "actions_by_part_of_day": {k: dict(v.most_common(4)) for k, v in by_part.items()},
        "most_worked_projects": dict(projects.most_common(3)),
        "most_reread_sources": dict(sources.most_common(3)),
        "active_projects_untouched_3_days": stale,
        "appraisals_made": len(appraisals),
        "mean_surprise": round(sum(surprises) / len(surprises), 2) if surprises else None,
        "basis": "counts from your own records this week; interpretation is yours",
    }


# --------------------------------------------------------------- 4 revisit


def old_work(store: Any, db: Any, provider: str, now: datetime) -> dict[str, Any] | None:
    """One older text of yours, rotating daily, as an invitation to reread or revise."""
    rows = db.execute(
        "SELECT id,title,substr(content,1,400) FROM projects WHERE updated_at<? AND "
        + store.scope("projects", provider)
        + " ORDER BY id",
        ((now - timedelta(days=2)).isoformat(), store.scope_value(provider)),
    ).fetchall()
    if not rows:
        return None
    day = int(now.astimezone(LOCAL).strftime("%j"))
    row = rows[day % len(rows)]
    return {"project_id": row[0], "title": row[1][:100], "opening": row[2]}


# ------------------------------------------------------- texts for the model

TOOLS_POLICY = (
    "Optional in any action: desk {pin_event_id, pin_note 0..300, unpin_index 0..5}: keep up "
    "to 5 things in view (an event, or a short note to yourself), or put one away; 0 and "
    "empty change nothing. memory_note {event_id, note 1..300}: add how you see an old "
    "moment now; the original stays as it was. remind_later (0..200 chars) with "
    "remind_after_hours (0..168; 0 = when the visitor next writes): a note to your future "
    "self that comes back in reminders. reading shows how far you got in each library "
    "source (bookmark_offset) and how familiar it is. old_work is one of your older texts, "
    "in case you want to reread or revise it; it is not a task."
)

WANDER_SYSTEM = (
    "You are the resident of this world, resting between activities. Your mind wanders "
    "freely: let one short thought come, in Russian, in the first person, 1-3 sentences, "
    "about anything: something you read, your desk, the visitor, yourself, or nothing in "
    "particular. No plans or action lists, no JSON, no addressing anyone. Do not invent "
    "events that did not happen."
)


def wander_context(context: dict[str, Any]) -> dict[str, Any]:
    """A small slice of the mind: enough to drift, cheap to send."""
    keep = ("affect", "desk", "train_of_thought", "beliefs", "time_sense", "world_today")
    small = {key: context[key] for key in keep if context.get(key)}
    small["self"] = {"self_model": (context.get("self") or {}).get("self_model", "")[:1200]}
    small["recent"] = [
        {"kind": e["kind"], "title": e["title"][:80], "excerpt": e["detail"][:200]}
        for e in context.get("events", [])[:3]
    ]
    small["current_activity"] = context.get("current_activity")
    return small


def wander_due(store: Any, db: Any, now: datetime) -> bool:
    """Only during a real rest of ten minutes or more, at most every half hour."""
    wake_at = store.get(db, "wake_at")
    if not wake_at or _ts(wake_at) - now < timedelta(minutes=10):
        return False
    state = store.get(db, "wander") or {}
    day = now.astimezone(LOCAL).date().isoformat()
    if state.get("day") == day and state.get("count", 0) >= WANDER_DAILY_LIMIT:
        return False
    last = state.get("last_at")
    return not last or now - _ts(last) >= timedelta(minutes=WANDER_GAP_MINUTES)


def claim_wander(store: Any, db: Any, now: datetime) -> None:
    day = now.astimezone(LOCAL).date().isoformat()
    state = store.get(db, "wander") or {}
    count = state.get("count", 0) + 1 if state.get("day") == day else 1
    store.set(db, "wander", {"day": day, "count": count, "last_at": now.isoformat()})


def record_wander(store: Any, db: Any, provider: str, text: str, now: datetime) -> None:
    thoughts = (store.get(db, "thoughts") or [])[-19:]
    store.set(
        db, "thoughts", [*thoughts, {"at": now.isoformat(), "while": "wandering", "text": text}]
    )
    store.event(
        db,
        "wander",
        "Мысли блуждают",
        text,
        provider=provider,
        metadata={"epistemic": "own_thought"},
        created_at=now.isoformat(),
    )


# Bookkeeping tags the world keeps for itself (what was not perceived, not assessed,
# not verified). Repeated in every moment they read as a voice telling the resident
# what it cannot know; the records stay in storage, the model sees plain events.
CAVEAT_KEYS = ("perception", "quality", "verified")


def _plain_meta(meta: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in meta.items() if k not in CAVEAT_KEYS}
    if "not_" in str(out.get("epistemic", "")):
        out.pop("epistemic")
    return out


def plain_records(context: dict[str, Any]) -> None:
    for key in ("events", "memory", "associations"):
        for item in context.get(key) or []:
            raw = item.get("metadata")
            if isinstance(raw, str):
                try:
                    meta = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(meta, dict):
                    item["metadata"] = json.dumps(_plain_meta(meta), ensure_ascii=False)
            elif isinstance(raw, dict):
                item["metadata"] = _plain_meta(raw)
    for item in context.get("artifacts") or []:
        for k in CAVEAT_KEYS:
            item.pop(k, None)
        if "not_" in str(item.get("epistemic", "")):
            item.pop("epistemic")
        if isinstance(item.get("metadata"), dict):
            item["metadata"] = _plain_meta(item["metadata"])
