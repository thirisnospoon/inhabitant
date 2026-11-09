"""Associative recall: meaning-based similarity between the present and old moments.

Vectors live in their own SQLite file next to the world, so the world schema is
unchanged and the index can be rebuilt from events at any time. Spending is
bounded by a daily token cap; any failure simply means "nothing came to mind".
"""

import json
import logging
import sqlite3
import threading
import urllib.request
from array import array
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MODEL = "text-embedding-3-small"
DIMENSIONS = 256
DAILY_TOKEN_CAP = 500_000  # about $0.01/day at $0.02 per million tokens
INDEXED_KINDS = (
    "write",
    "wander",
    "keep_fragment",
    "read_source",
    "reflect",
    "sleep",
    "chat",
    "conversation",
    "send_message",
    "search_web",
    "fetch_source",
    "plan_project",
    "finish",
)

Transport = Callable[[list[str]], tuple[list[list[float]], int]]


def _openai_transport(key_file: Path) -> Transport:
    def call(texts: list[str]) -> tuple[list[list[float]], int]:
        key = key_file.read_text(encoding="utf-8").strip()
        request = urllib.request.Request(
            "https://api.openai.com/v1/embeddings",
            data=json.dumps({"model": MODEL, "input": texts, "dimensions": DIMENSIONS}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read().decode())
        vectors = [item["embedding"] for item in sorted(body["data"], key=lambda d: d["index"])]
        return vectors, int(body.get("usage", {}).get("total_tokens", 0))

    return call


class Associations:
    def __init__(self, store: Any, provider: str, path: Path, transport: Transport):
        self.store = store
        self.provider = provider
        self.path = path
        self.transport = transport
        self.lock = threading.Lock()
        self._cache: dict[int, array] | None = None
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS vectors(event_id INTEGER PRIMARY KEY, vec BLOB)")
            db.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")

    @classmethod
    def openai(cls, store: Any, provider: str, data_dir: Path, key_file: Path) -> "Associations":
        return cls(store, provider, data_dir / "associations.sqlite3", _openai_transport(key_file))

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=15)
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def _meta(self, db: sqlite3.Connection, key: str, default: Any = None) -> Any:
        row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def _set(self, db: sqlite3.Connection, key: str, value: Any) -> None:
        db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))

    def _embed(self, texts: list[str]) -> list[list[float]] | None:
        day = "tokens:" + datetime.now(UTC).date().isoformat()
        estimate = sum(len(t) for t in texts) // 2 + 1
        with self._db() as db:
            used = self._meta(db, day, 0)
            if used + estimate > DAILY_TOKEN_CAP:
                return None
        vectors, tokens = self.transport(texts)
        with self._db() as db:
            self._set(db, day, self._meta(db, day, 0) + (tokens or estimate))
        return vectors

    def usage_today(self) -> int:
        with self._db() as db:
            return int(self._meta(db, "tokens:" + datetime.now(UTC).date().isoformat(), 0))

    def index_new(self, batch: int = 32, rounds: int = 4) -> int:
        """Embed events the index has not seen yet; returns how many were added."""
        if not self.lock.acquire(blocking=False):
            return 0
        added = 0
        try:
            for _ in range(rounds):
                with self._db() as db:
                    watermark = self._meta(db, "watermark", 0)
                with self.store.transaction() as world:
                    rows = world.execute(
                        "SELECT id,kind,title,detail FROM events WHERE "
                        + self.store.scope("events", self.provider)
                        + " AND id>? AND kind IN ("
                        + ",".join("?" * len(INDEXED_KINDS))
                        + ") ORDER BY id LIMIT ?",
                        (self.store.scope_value(self.provider), watermark, *INDEXED_KINDS, batch),
                    ).fetchall()
                if not rows:
                    break
                texts = [f"{row['title']}\n{row['detail'][:1500]}" for row in rows]
                vectors = self._embed(texts)
                if vectors is None:
                    break
                with self._db() as db:
                    for row, vector in zip(rows, vectors, strict=True):
                        db.execute(
                            "INSERT OR REPLACE INTO vectors VALUES (?,?)",
                            (row["id"], array("f", vector).tobytes()),
                        )
                        if self._cache is not None:
                            self._cache[row["id"]] = array("f", vector)
                    self._set(db, "watermark", rows[-1]["id"])
                added += len(rows)
        except Exception as exc:  # noqa: BLE001 - recall is optional, never a failed step
            logger.warning("Association indexing deferred (%s)", type(exc).__name__)
        finally:
            self.lock.release()
        return added

    def _vectors(self) -> dict[int, array]:
        if self._cache is None:
            cache = {}
            with self._db() as db:
                for event_id, blob in db.execute("SELECT event_id, vec FROM vectors"):
                    vector = array("f")
                    vector.frombytes(blob)
                    cache[event_id] = vector
            self._cache = cache
        return self._cache

    def recall(self, cue: str, exclude: set[int], limit: int = 3) -> list[tuple[int, float]]:
        cue = cue.strip()[:1500]
        if not cue:
            return []
        try:
            embedded = self._embed([cue])
        except Exception as exc:  # noqa: BLE001 - nothing comes to mind
            logger.warning("Association recall skipped (%s)", type(exc).__name__)
            return []
        if not embedded:
            return []
        query = embedded[0]
        scored = [
            (event_id, sum(a * b for a, b in zip(query, vector, strict=False)))
            for event_id, vector in self._vectors().items()
            if event_id not in exclude
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(event_id, round(score, 3)) for event_id, score in scored[:limit] if score > 0.3]
