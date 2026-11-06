"""Snapshot export of user-owned history; no configuration, keys, or prompts."""

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from app.storage import Store


def records(path: Path, provider: str, *, store: Store | None = None) -> Iterator[str]:
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row

    def line(kind: str, row: dict) -> str:
        return json.dumps({"record_type": kind, "data": row}, ensure_ascii=False) + "\n"

    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield line(
            "manifest",
            {
                "format": "digital-life-jsonl",
                "version": 1,
                "provider": provider,
                "world_id": store.world_id if store else None,
                "schema_version": db.execute("PRAGMA user_version").fetchone()[0],
            },
        )
        for key in ("character", "paused", "current_activity", "wake_at", "life_state"):
            row = db.execute(
                "SELECT value FROM meta WHERE key=?", (store.meta_key(key) if store else key,)
            ).fetchone()
            if row:
                yield line("state", {"key": key, "value": json.loads(row["value"])})
        for table in ("events", "projects", "messages", "summaries", "library_sources"):
            available = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if not available:
                continue
            query = f"SELECT * FROM {table} WHERE provider=?"
            params = (provider,)
            if table == "events":
                query = f"SELECT * FROM {table} WHERE provider IN (?, 'system') ORDER BY id"
            if store is not None:
                query = f"SELECT * FROM {table} WHERE {store.scope(table, provider, system=table == 'events')}"
                if table == "events":
                    query += " ORDER BY id"
                params = (store.scope_value(provider),)
            for row in db.execute(query, params):
                kind = {"summaries": "summary", "library_sources": "library_source"}.get(
                    table, table.rstrip("s")
                )
                yield line(kind, dict(row))
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='project_versions'"
        ).fetchone():
            predicate = store.scope("projects", provider, "p") if store else "p.provider=?"
            value = store.scope_value(provider) if store else provider
            for row in db.execute(
                "SELECT v.* FROM project_versions v JOIN projects p ON p.id=v.project_id WHERE "
                + predicate
                + " ORDER BY v.project_id,v.version",
                (value,),
            ):
                yield line("project_version", dict(row))
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_records'"
        ).fetchone():
            world_id = store.owner(provider) if store else "legacy:" + provider
            for row in db.execute(
                "SELECT * FROM knowledge_records WHERE world_id=? ORDER BY id", (world_id,)
            ):
                yield line("knowledge_record", dict(row))
            for row in db.execute(
                "SELECT v.* FROM knowledge_versions v JOIN knowledge_records r ON r.id=v.knowledge_id "
                "WHERE r.world_id=? ORDER BY v.knowledge_id,v.version",
                (world_id,),
            ):
                yield line("knowledge_version", dict(row))
    finally:
        db.close()
