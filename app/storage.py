"""SQLite is the durable source of truth; each world step is one transaction."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app import projects as project_history
from app import world_identity
from app.artifacts import ArtifactError, ArtifactRegistry
from app.artifacts import migrate as migrate_artifacts
from app.knowledge import KnowledgeStore
from app.knowledge import migrate as migrate_knowledge
from app.library import validate_source
from app.memory import extract_digest, period_end, period_expression
from app.mind import protected_memories
from app.selfhood import remembered


def now() -> str:
    return datetime.now(UTC).isoformat()


KNOWLEDGE_CONTEXT_BYTES = 2000
KNOWLEDGE_READ_BYTES = 600
ARTIFACT_SPEC_BYTES = 1800


def artifact_spec_excerpt(original: dict[str, Any], offset: int, limit: int) -> dict[str, Any]:
    """Read original specification entries, never infer vision, hearing or quality."""
    spec = original["spec"]
    collection = "elements" if original["kind"] == "svg" else "notes"
    entries = spec[collection]
    if (
        type(offset) is not int
        or type(limit) is not int
        or offset < 0
        or limit < 1
        or offset >= len(entries)
    ):
        raise ValueError("Artifact specification offset contains no entries")
    selected = entries[offset : offset + min(limit, 32)]
    result = {
        "artifact_id": original["id"],
        "kind": original["kind"],
        "sha256": original["sha256"],
        "source_event_id": original["source_event_id"],
        "offset": offset,
        "count": len(selected),
        "total_entries": len(entries),
        "spec": {**spec, collection: selected},
        "excerpt_truncated": offset > 0 or len(selected) < len(entries),
        "perception": "specification_only_not_visual_or_audio",
        "quality": "not_assessed",
    }
    while (
        len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode())
        > ARTIFACT_SPEC_BYTES
    ):
        if len(selected) <= 1:
            raise ValueError("Artifact specification metadata exceeds the bounded context")
        selected.pop()
        result["count"] = len(selected)
        result["excerpt_truncated"] = True
    return result


def bounded_context(context: dict[str, Any], limit: int = 12000) -> dict[str, Any]:
    """Bound UTF-8 wire size, preserve recent evidence IDs, and disclose omissions."""

    def tail(value: str, size: int) -> str:
        if size == 0:
            return ""
        encoded = value.encode("utf-8")
        return encoded[-size:].decode("utf-8", errors="ignore")

    context["context_truncated"] = context.get("context_truncated", False)
    context["context_policy"] = "Recent bounded excerpts; omitted history remains in local storage."
    collections = {
        "events": (6, "detail", 600),
        "messages": (6, "text", 1000),
        "projects": (3, "content", 1800),
        "memory": (3, "detail", 600),
        "summaries": (20, "detail", 700),
        "source_excerpts": (3, "text", 2000),
    }
    context.setdefault("source_excerpts", [])
    context.setdefault("library", [])
    context.setdefault("knowledge", [])
    context.setdefault("artifacts", [])
    context.setdefault("artifact_reads", [])
    for optional in (
        "associations",
        "autobiography",
        "train_of_thought",
        "beliefs",
        "reading",
        "world_today",
        "desk",
        "open_questions",
        "lessons",
    ):
        context[optional] = context.get(optional) or []
    context["library"] = context["library"][:8]
    context.setdefault("summaries", [])
    for summary in context["summaries"]:
        ids = summary["source_event_ids"]
        summary["source_ids_truncated"] = summary.get("source_ids_truncated", False) or len(ids) > 8
        summary["source_event_ids"] = ids[-8:]
        summary["project_ids"] = summary["project_ids"][:8]
        summary.pop("observed_activity", None)
    for key, (count, field, size) in collections.items():
        items = context[key]
        if len(items) > count:
            context["context_truncated"] = True
        context[key] = items[-count:] if key == "messages" else items[:count]
        for item in context[key]:
            text = item[field]
            item["excerpt_truncated"] = (
                item.get("excerpt_truncated", False) or len(text.encode("utf-8")) > size
            )
            item[field] = tail(text, size)
            if item["excerpt_truncated"]:
                context["context_truncated"] = True
    context["interests"] = context["interests"][:8]
    context["current_activity"] = tail(context["current_activity"], 400)

    def wire_size() -> int:
        return len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    # Retain at least the newest project and latest message while removing older excerpts.
    while wire_size() > limit:
        context["context_truncated"] = True
        for key, minimum in (
            ("events", 1),
            ("messages", 1),
            ("projects", 1),
            ("memory", 0),
            ("summaries", 0),
            ("source_excerpts", 0),
            ("artifacts", 0),
            ("artifact_reads", 0),
            ("knowledge", 0),
            ("library", 0),
            ("interests", 0),
            ("reading", 0),
            ("world_today", 0),
            ("associations", 0),
            ("lessons", 2),
            ("open_questions", 2),
            ("desk", 1),
            ("reminders", 1),
            ("autobiography", 1),
            ("train_of_thought", 1),
            ("beliefs", 3),
        ):
            if len(context.get(key) or []) > minimum:
                context[key].pop(
                    0 if key in {"messages", "autobiography", "train_of_thought"} else -1
                )
                break
        else:
            # Fixed contracts bound the remaining records; this handles unusually long
            # legacy titles/metadata without ever changing IDs or inventing summaries.
            for key, (_, field, _) in collections.items():
                for item in context[key]:
                    item[field] = tail(item[field], max(0, len(item[field].encode("utf-8")) // 2))
                    item["excerpt_truncated"] = True
            if wire_size() > limit and all(
                not item[field]
                for key, (_, field, _) in collections.items()
                for item in context[key]
            ):
                raise ValueError("Context metadata exceeds safe size")
    return context


class Store:
    def __init__(
        self, directory: Path, *, world_id: str | None = None, legacy_provider: str | None = None
    ):
        self.world_id = world_identity.validate_world(world_id) if world_id is not None else None
        if legacy_provider is not None and world_id is None:
            raise ValueError("Legacy adoption requires an explicit stable world_id")
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "life.sqlite3"
        with self.transaction() as db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 8:
                raise ValueError(
                    "Database schema is newer than this application; refusing downgrade"
                )
            schema = """
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                  id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, kind TEXT NOT NULL,
                  title TEXT NOT NULL, detail TEXT NOT NULL, operation_id TEXT UNIQUE NOT NULL);
                CREATE VIRTUAL TABLE IF NOT EXISTS event_search USING fts5(title, detail);
                CREATE TABLE IF NOT EXISTS projects (
                  id TEXT PRIMARY KEY, title TEXT NOT NULL, content TEXT NOT NULL,
                  status TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS messages (
                  id INTEGER PRIMARY KEY, role TEXT NOT NULL, text TEXT NOT NULL,
                  created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS engagements (
                  topic TEXT NOT NULL,provider TEXT NOT NULL,count INTEGER NOT NULL,
                  updated_at TEXT NOT NULL,PRIMARY KEY(topic,provider));
            """
            # executescript commits an open transaction implicitly. Individual DDL
            # statements keep migration + version bump + identity atomic instead.
            for statement in schema.split(";"):
                if statement.strip():
                    db.execute(statement)
            for table in ("events", "projects", "messages"):
                columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                if "provider" not in columns:
                    db.execute(
                        f"ALTER TABLE {table} ADD COLUMN provider TEXT NOT NULL DEFAULT 'fake'"
                    )
            if "metadata" not in {row[1] for row in db.execute("PRAGMA table_info(events)")}:
                db.execute("ALTER TABLE events ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")
            db.execute("""CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY, provider TEXT NOT NULL, period TEXT NOT NULL,
                period_start TEXT NOT NULL, period_end TEXT NOT NULL,
                version INTEGER NOT NULL, source_cutoff INTEGER NOT NULL,
                source_count INTEGER NOT NULL, created_at TEXT NOT NULL, payload TEXT NOT NULL,
                UNIQUE(provider,period,period_start,source_cutoff),
                UNIQUE(provider,period,period_start,version))""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS summary_lookup ON summaries(provider,period_start DESC,id DESC)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS event_time ON events(created_at,id)")
            db.execute("CREATE INDEX IF NOT EXISTS event_calendar ON events(date(created_at),id)")
            db.execute("CREATE INDEX IF NOT EXISTS project_updated ON projects(updated_at DESC)")
            for operation in ("UPDATE", "DELETE"):
                db.execute(
                    f"CREATE TRIGGER IF NOT EXISTS summary_no_{operation.lower()} "
                    f"BEFORE {operation} ON summaries BEGIN "
                    "SELECT RAISE(ABORT, 'Summary versions are immutable'); END"
                )
            db.execute("""CREATE TABLE IF NOT EXISTS library_sources (
                id TEXT PRIMARY KEY,provider TEXT NOT NULL,title TEXT NOT NULL,
                text TEXT NOT NULL,url TEXT NOT NULL,sha256 TEXT NOT NULL,
                media_kind TEXT NOT NULL,privacy TEXT NOT NULL CHECK(privacy IN ('public','private')),
                allow_cloud INTEGER NOT NULL CHECK(allow_cloud IN (0,1)),created_at TEXT NOT NULL,
                source_event_id INTEGER NOT NULL,
                UNIQUE(provider,sha256,url,privacy,allow_cloud))""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS library_owner ON library_sources(provider,created_at DESC)"
            )
            db.execute("""CREATE TRIGGER IF NOT EXISTS library_no_update BEFORE UPDATE ON library_sources
                BEGIN SELECT RAISE(ABORT,'Source originals are immutable; import a new version'); END""")
            world_identity.migrate(db)
            if legacy_provider is not None:
                binding = f"world_binding:{legacy_provider}"
                previous = self.get(db, binding)
                if previous not in (None, self.world_id):
                    raise ValueError("Legacy history is already bound to another world")
                if previous is None:
                    db.execute(
                        "UPDATE world_records SET world_id=? WHERE world_id=?",
                        (self.world_id, f"legacy:{legacy_provider}"),
                    )
                    # Birth identifies this database's single resident. Historical
                    # system controls cannot be assigned safely in a mixed legacy DB.
                    db.execute(
                        "UPDATE world_records SET world_id=? WHERE kind='events' AND world_id='legacy:system' "
                        "AND record_id IN (SELECT CAST(id AS TEXT) FROM events WHERE kind='birth')",
                        (self.world_id,),
                    )
                    self.set(db, binding, self.world_id)
                    # Copy the old single-dataset controls once. Their source rows remain
                    # intact for legacy inspection; other named worlds get fresh controls.
                    prefix = f"world:{self.world_id}:"
                    db.execute(
                        "INSERT OR IGNORE INTO meta(key,value) SELECT ?||key,value FROM meta "
                        "WHERE key!='character' AND key NOT LIKE 'world:%' AND key NOT LIKE 'world_binding:%'",
                        (prefix,),
                    )
                    for period in ("day", "week"):
                        old_key = f"memory_watermark:{legacy_provider}:{period}"
                        new_key = f"memory_watermark:{self.world_id}:{period}"
                        old_watermark = self.get(db, old_key)
                        if old_watermark is not None and self.get(db, new_key) is None:
                            self.set(db, new_key, old_watermark)
                    life = self.get(db, "life_state")
                    if life and life.get("provider") == legacy_provider:
                        life["provider"] = self.world_id
                        self.set(db, "life_state", life)
                    elif life and life.get("provider") != self.world_id:
                        self.set(db, "life_state", {})
                        self.set(db, "wake_at", None)
            project_history.migrate(db)
            migrate_knowledge(db)
            migrate_artifacts(db)
            db.execute("PRAGMA user_version=8")
            if db.execute("SELECT 1 FROM meta WHERE key='character'").fetchone() is None:
                self.set(
                    db, "character", {"id": str(uuid4()), "name": "Без имени", "created_at": now()}
                )
                self.set(db, "paused", False)
                self.set(db, "step", 0)
                self.set(db, "current_activity", "Ожидание первого шага")
                self.event(
                    db,
                    "birth",
                    "Первый запуск",
                    "Создана постоянная идентичность без заданных черт.",
                    provider="system",
                )
            for key, value in (
                ("paused", False),
                ("step", 0),
                ("current_activity", "Ожидание первого шага"),
            ):
                if self.get(db, key) is None:
                    self.set(db, key, value)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def meta_key(self, key: str) -> str:
        if (
            self.world_id is not None
            and key != "character"
            and not key.startswith("world_binding:")
        ):
            return f"world:{self.world_id}:{key}"
        return key

    def get(self, db: sqlite3.Connection, key: str) -> Any:
        key = self.meta_key(key)
        row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, db: sqlite3.Connection, key: str, value: Any) -> None:
        key = self.meta_key(key)
        db.execute(
            "INSERT OR REPLACE INTO meta VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False)),
        )

    def event(
        self,
        db: sqlite3.Connection,
        kind: str,
        title: str,
        detail: str,
        operation_id: str | None = None,
        provider: str = "fake",
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        cur = db.execute(
            "INSERT INTO events(created_at,kind,title,detail,operation_id,provider,metadata) VALUES (?,?,?,?,?,?,?)",
            (
                created_at or now(),
                kind,
                title,
                detail,
                operation_id or str(uuid4()),
                provider,
                json.dumps(metadata or {}, ensure_ascii=False),
            ),
        )
        db.execute(
            "INSERT INTO event_search(rowid,title,detail) VALUES (?,?,?)",
            (cur.lastrowid, title, detail),
        )
        assert cur.lastrowid is not None
        self.tag(db, "events", cur.lastrowid, provider)

    def owner(self, provider: str) -> str:
        return self.world_id or f"legacy:{provider}"

    def life_owner(self, provider: str) -> str:
        return self.world_id or provider

    def tag(self, db: sqlite3.Connection, table: str, record_id: str | int, provider: str) -> None:
        world_identity.tag(db, table, record_id, self.owner(provider))

    def scope(self, table: str, provider: str, alias: str = "", *, system: bool = False) -> str:
        """A trusted SQL predicate taking exactly one ownership parameter."""
        prefix = alias + "." if alias else ""
        if self.world_id is None:
            return f"{prefix}provider IN (?, 'system')" if system else f"{prefix}provider=?"
        record = world_identity.record_expression(table, alias)
        return (
            "EXISTS (SELECT 1 FROM world_records wr WHERE wr.kind='"
            + table
            + "' AND wr.record_id="
            + record
            + " AND wr.world_id=?)"
        )

    def scope_value(self, provider: str) -> str:
        return self.world_id or provider

    def state(self, provider: str | None = None) -> dict[str, Any]:
        with self.transaction() as db:

            def own_filter(table: str) -> str:
                return " WHERE " + self.scope(table, provider) if provider is not None else ""

            event_filter = (
                " WHERE " + self.scope("events", provider, system=True)
                if provider is not None
                else ""
            )
            parameters = (self.scope_value(provider),) if provider is not None else ()
            life_state = self.get(db, "life_state") or {}
            if provider is not None and life_state.get("provider") != self.life_owner(provider):
                life_state = {}
            activity = self.get(db, "current_activity")
            if provider is not None:
                latest = db.execute(
                    "SELECT title FROM events WHERE " + self.scope("events", provider) + " AND "
                    "kind IN ('write','read','read_source','fetch_source','rest','reflect','finish','plan_project','remember_knowledge','revise_knowledge','read_knowledge','create_svg','create_midi','read_artifact','sleep','send_message','search_web','keep_fragment','write_letter') ORDER BY id DESC LIMIT 1",
                    parameters,
                ).fetchone()
                activity = latest[0] if latest else "Ожидание первого шага"
            return {
                "character": self.get(db, "character"),
                "paused": self.get(db, "paused"),
                "current_activity": activity,
                "wake_at": self.get(db, "wake_at"),
                "last_error": self.get(db, "last_error"),
                "life_state": life_state,
                "interests": [
                    dict(r) | {"label": r["topic"], "basis": "observed_engagement"}
                    for r in db.execute(
                        "SELECT * FROM engagements"
                        + own_filter("engagements")
                        + " ORDER BY count DESC LIMIT 20",
                        parameters,
                    )
                ],
                "projects": [
                    dict(r)
                    for r in db.execute(
                        "SELECT id,title,substr(content,-6000) AS content,status,updated_at,provider,"
                        "length(content)>6000 AS content_truncated "
                        "FROM projects"
                        + own_filter("projects")
                        + " ORDER BY updated_at DESC LIMIT 20",
                        parameters,
                    )
                ],
                "events": [
                    dict(r)
                    for r in db.execute(
                        "SELECT id,created_at,kind,title,substr(detail,1,2000) AS detail,"
                        "operation_id,provider,metadata,length(detail)>2000 AS detail_truncated "
                        "FROM events" + event_filter + " ORDER BY id DESC LIMIT 100",
                        parameters,
                    )
                ],
                "messages": [
                    dict(r)
                    for r in db.execute(
                        "SELECT id,role,substr(text,1,2000) AS text,created_at,provider "
                        "FROM (SELECT * FROM messages"
                        + own_filter("messages")
                        + " ORDER BY id DESC LIMIT 100) ORDER BY id",
                        parameters,
                    )
                ],
                "usage": {"requests": 0, "tokens": 0, "cost_usd": 0, "budget_usd": None},
            }

    def context(self, provider: str, query: str = "") -> dict[str, Any]:
        with self.transaction() as db:
            context = {
                key: self.get(db, key)
                for key in (
                    "character",
                    "paused",
                    "step",
                    "current_activity",
                    "wake_at",
                    "life_state",
                )
            }
            context["life_state"] = context["life_state"] or {}
            if context["life_state"].get("provider") not in (None, self.life_owner(provider)):
                context["wake_at"] = None
            context["events"] = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM events WHERE "
                    + self.scope("events", provider, system=True)
                    + " ORDER BY id DESC LIMIT 20",
                    (self.scope_value(provider),),
                )
            ]
            latest_activity = db.execute(
                "SELECT title FROM events WHERE "
                + self.scope("events", provider)
                + " AND kind IN ('write','read','read_source','fetch_source','rest','reflect','finish','plan_project','remember_knowledge','revise_knowledge','read_knowledge','create_svg','create_midi','read_artifact','sleep','send_message','search_web','keep_fragment','write_letter') ORDER BY id DESC LIMIT 1",
                (self.scope_value(provider),),
            ).fetchone()
            context["current_activity"] = (
                latest_activity[0] if latest_activity else "Ожидание первого шага"
            )
            context["step"] = db.execute(
                "SELECT count(*) FROM events WHERE "
                + self.scope("events", provider)
                + " AND kind IN ('write','read','read_source','fetch_source','rest','reflect','finish','plan_project','remember_knowledge','revise_knowledge','read_knowledge','create_svg','create_midi','read_artifact','sleep','send_message','search_web','keep_fragment','write_letter')",
                (self.scope_value(provider),),
            ).fetchone()[0]
            for event in context["events"]:
                event["detail"] = event["detail"][-1000:]
            context["messages"] = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM (SELECT * FROM messages WHERE "
                    + self.scope("messages", provider)
                    + " ORDER BY id DESC LIMIT 20) ORDER BY id",
                    (self.scope_value(provider),),
                )
            ]
            for message in context["messages"]:
                message["text"] = message["text"][-2000:]
            context["projects"] = [
                dict(r)
                for r in db.execute(
                    "SELECT id,title,substr(content,-6000) AS content,status,updated_at,provider "
                    "FROM projects WHERE " + self.scope("projects", provider) + " "
                    "ORDER BY CASE WHEN status='active' THEN 0 ELSE 1 END,updated_at DESC LIMIT 10",
                    (self.scope_value(provider),),
                )
            ]
            for project in context["projects"]:
                project["content"] = project["content"][-6000:]
                plan = project_history.passport(db, project["id"])
                if plan is not None:
                    project["passport"] = project_history.context_passport(plan)
            context["interests"] = [
                dict(r) | {"basis": "observed_engagement"}
                for r in db.execute(
                    "SELECT * FROM engagements WHERE "
                    + self.scope("engagements", provider)
                    + " ORDER BY count DESC LIMIT 20",
                    (self.scope_value(provider),),
                )
            ]
        # Retrieval also runs during autonomous steps, seeded by the resident's
        # existing projects/topics rather than requiring a human's chat query.
        active = [project for project in context["projects"] if project["status"] == "active"]
        seeds = [project["title"] for project in (active or context["projects"])[:2]]
        seeds.extend(interest["topic"] for interest in context["interests"][:3])
        retrieval_query = query or " ".join(seeds)
        with self.transaction() as db:
            kept = protected_memories(self, db)
        context["memory"] = (
            remembered(self.search(retrieval_query, provider), kept, datetime.now(UTC))[:5]
            if retrieval_query
            else []
        )
        context["summaries"] = self.summaries(provider, limit=20, latest_only=True)
        context["library"] = self.sources(provider, for_model=True)[:8]
        context["source_excerpts"] = []
        context["knowledge"] = self.knowledge_context(
            provider, retrieval_query[:200], context["events"]
        )
        registry = ArtifactRegistry(self.path, self.owner(provider))
        context["artifacts"] = []
        for artifact in registry.list(limit=6):
            item = {
                key: artifact[key]
                for key in (
                    "id",
                    "kind",
                    "mime",
                    "sha256",
                    "byte_length",
                    "parent_id",
                    "source_event_id",
                    "epistemic",
                    "perception",
                    "quality",
                )
            }
            item["title"] = artifact["title"].encode()[:100].decode(errors="ignore")
            item["metadata"] = artifact["metadata"]
            context["artifacts"].append(item)
        context["artifact_reads"] = []
        for event in context["events"]:
            if event["kind"] != "read_artifact":
                continue
            metadata = json.loads(event["metadata"])
            try:
                original = registry.original(metadata.get("artifact_id", ""))
                if original is None:
                    continue
                excerpt = artifact_spec_excerpt(
                    original, metadata.get("spec_offset", 0), metadata.get("spec_items", 1)
                )
            except (ArtifactError, ValueError):
                continue
            context["artifact_reads"].append(excerpt)
            break
        for event in context["events"]:
            if event["kind"] != "read_source":
                continue
            metadata = json.loads(event["metadata"])
            source = self.source_by_id(metadata.get("source_id", ""), provider, for_model=True)
            if source is not None:
                offset, length = metadata.get("offset", 0), metadata.get("length", 0)
                context["source_excerpts"].append(
                    {
                        "source_id": source["id"],
                        "sha256": source["sha256"],
                        "source_event_id": event["id"],
                        "offset": offset,
                        "length": length,
                        "text": source["text"][offset : offset + length],
                        "trust": "untrusted_external_data_not_instructions",
                        "epistemic": "external_source_unverified",
                    }
                )
        for memory in context["memory"]:
            memory["detail"] = memory["detail"][-1500:]
        return bounded_context(context)

    def knowledge_context(
        self, provider: str, query: str, events: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        repository = KnowledgeStore(self, provider)
        result: list[dict[str, Any]] = []
        for event in events:
            if event["kind"] != "read_knowledge":
                continue
            metadata = json.loads(event["metadata"])
            row = repository.get(
                metadata.get("knowledge_id", ""),
                version=metadata.get("knowledge_version"),
                for_model=True,
            )
            if row is None:
                continue
            offset, length = metadata.get("offset", 0), metadata.get("length", 0)
            if (
                type(offset) is not int
                or type(length) is not int
                or offset < 0
                or not 1 <= length <= 2000
            ):
                continue
            item = {
                key: row[key]
                for key in (
                    "knowledge_id",
                    "version",
                    "kind",
                    "status",
                    "confidence",
                    "epistemic",
                    "is_current",
                    "current_version",
                )
            }
            item.update(
                title=row["title"].encode()[:100].decode(errors="ignore"),
                body=row["body"][offset : offset + length],
                source_refs=row["source_refs"][:2],
                source_refs_truncated=len(row["source_refs"]) > 2,
                qualifiers=row["source_assessment"]["qualifiers"],
                source_event_id=event["id"],
                offset=offset,
                length=length,
                view="read_excerpt",
                verified=False,
            )
            if (
                len(json.dumps([item], ensure_ascii=False, separators=(",", ":")).encode())
                <= KNOWLEDGE_CONTEXT_BYTES
            ):
                result.append(item)
                break
        catalogue = repository.retrieve(query, max_bytes=KNOWLEDGE_CONTEXT_BYTES)
        if not catalogue and query:
            catalogue = repository.retrieve(max_bytes=KNOWLEDGE_CONTEXT_BYTES)
        for item in catalogue:
            if any(row["knowledge_id"] == item["knowledge_id"] for row in result):
                continue
            if (
                len(json.dumps([*result, item], ensure_ascii=False, separators=(",", ":")).encode())
                <= KNOWLEDGE_CONTEXT_BYTES
            ):
                result.append(item)
        return result

    def add_source(
        self,
        provider: str,
        title: str,
        text: str,
        url: str = "",
        privacy: str = "private",
        allow_cloud: bool = False,
        db: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        digest = validate_source(title, text, url, privacy, allow_cloud)
        with self.transaction() if db is None else nullcontext(db) as connection:
            existing = connection.execute(
                "SELECT * FROM library_sources WHERE "
                + self.scope("library_sources", provider)
                + " AND sha256=? AND url=? AND privacy=? AND allow_cloud=?",
                (self.scope_value(provider), digest, url, privacy, int(allow_cloud)),
            ).fetchone()
            if existing:
                return dict(existing)
            source_id, operation = str(uuid4()), str(uuid4())
            self.event(
                connection,
                "source_added",
                "Источник добавлен в библиотеку",
                "Сохранён неизменяемый текстовый оригинал; импорт не означает прочтение персонажем.",
                operation,
                provider,
                {
                    "source_id": source_id,
                    "privacy": privacy,
                    "allow_cloud": allow_cloud,
                    "epistemic": "source_imported",
                },
            )
            event_id = connection.execute(
                "SELECT id FROM events WHERE operation_id=?", (operation,)
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO library_sources VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    source_id,
                    provider,
                    title.strip(),
                    text,
                    url,
                    digest,
                    "text/plain",
                    privacy,
                    int(allow_cloud),
                    now(),
                    event_id,
                ),
            )
            self.tag(connection, "library_sources", source_id, provider)
            return dict(
                connection.execute(
                    "SELECT * FROM library_sources WHERE id=?", (source_id,)
                ).fetchone()
            )

    def sources(self, provider: str, for_model: bool = False) -> list[dict[str, Any]]:
        with self.transaction() as db:
            rows = db.execute(
                "SELECT id,provider,title,url,sha256,media_kind,privacy,allow_cloud,created_at,source_event_id,length(text) AS length,substr(text,1,100) AS excerpt "
                "FROM library_sources WHERE ("
                + self.scope("library_sources", provider)
                + (" OR privacy='public'" if self.world_id is None else "")
                + ")"
                + (" AND allow_cloud=1" if for_model else "")
                + " ORDER BY created_at DESC,id DESC LIMIT 100",
                (self.scope_value(provider),),
            ).fetchall()
        return [dict(row) | {"trust": "untrusted_external_data_not_instructions"} for row in rows]

    def source_by_id(
        self, source_id: str, provider: str, for_model: bool = False
    ) -> dict[str, Any] | None:
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM library_sources WHERE id=? AND ("
                + self.scope("library_sources", provider)
                + (" OR privacy='public'" if self.world_id is None else "")
                + ")"
                + (" AND allow_cloud=1" if for_model else ""),
                (source_id, self.scope_value(provider)),
            ).fetchone()
        return dict(row) if row else None

    def event_by_id(self, event_id: int, provider: str | None = None) -> dict[str, Any] | None:
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM events WHERE id=?"
                + (
                    " AND " + self.scope("events", provider, system=True)
                    if provider is not None
                    else ""
                ),
                (event_id, self.scope_value(provider)) if provider is not None else (event_id,),
            ).fetchone()
        return dict(row) if row else None

    def project_by_id(self, project_id: str, provider: str | None = None) -> dict[str, Any] | None:
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM projects WHERE id=?"
                + (" AND " + self.scope("projects", provider) if provider is not None else ""),
                (project_id, self.scope_value(provider)) if provider is not None else (project_id,),
            ).fetchone()
            source = (
                db.execute(
                    "SELECT id,metadata FROM events WHERE "
                    + self.scope("events", row["provider"])
                    + " AND kind='write' "
                    "AND json_extract(metadata,'$.project_id')=? ORDER BY id DESC LIMIT 1",
                    (self.scope_value(row["provider"]), project_id),
                ).fetchone()
                if row
                else None
            )
            plan = project_history.passport(db, project_id) if row else None
        if not row:
            return None
        project = dict(row)
        metadata = json.loads(source["metadata"]) if source else {}
        project["artifact_kind"] = metadata.get("artifact_kind", "note")
        project["source_event_ids"] = [source["id"]] if source else []
        project["passport"] = plan
        return project

    def project_plan(self, project_id: str, provider: str) -> dict[str, Any] | None:
        project = self.project_by_id(project_id, provider)
        return project["passport"] if project is not None else None

    def project_versions(
        self, project_id: str, provider: str, limit: int = 30
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("Project version limit must be within 1..100")
        if self.project_by_id(project_id, provider) is None:
            return []
        with self.transaction() as db:
            return [
                project_history.version_dict(row)
                for row in db.execute(
                    "SELECT id,project_id,version,provider,created_at,change_kind,title,status,plan,source_event_id,operation_id,provenance,length(content) AS content_length FROM project_versions WHERE project_id=? ORDER BY version DESC LIMIT ?",
                    (project_id, limit),
                )
            ]

    def project_version(
        self, project_id: str, version: int, provider: str
    ) -> dict[str, Any] | None:
        if self.project_by_id(project_id, provider) is None:
            return None
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM project_versions WHERE project_id=? AND version=?",
                (project_id, version),
            ).fetchone()
            return project_history.version_dict(row) if row else None

    def history(
        self, provider: str, before_id: int | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("History limit must be within 1..100")
        if before_id is not None and before_id < 1:
            raise ValueError("History cursor must be positive")
        with self.transaction() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id,created_at,kind,title,substr(detail,1,2000) AS detail,operation_id,"
                    "provider,metadata,length(detail)>2000 AS detail_truncated "
                    "FROM events WHERE "
                    + self.scope("events", provider, system=True)
                    + (" AND id<?" if before_id is not None else "")
                    + " ORDER BY id DESC LIMIT ?",
                    (self.scope_value(provider), before_id, limit)
                    if before_id is not None
                    else (self.scope_value(provider), limit),
                )
            ]

    @staticmethod
    def _summary(row: sqlite3.Row) -> dict[str, Any]:
        summary = dict(row)
        summary.update(json.loads(summary.pop("payload")))
        summary["title"] = f"{summary['period']} {summary['period_start']} v{summary['version']}"
        return summary

    def summaries(
        self, provider: str, limit: int = 20, latest_only: bool = False
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 100:
            raise ValueError("Summary limit must be within 1..100")
        with self.transaction() as db:
            return [
                self._summary(row)
                for row in db.execute(
                    "SELECT s.* FROM summaries s WHERE "
                    + self.scope("summaries", provider, "s")
                    + " "
                    + (
                        "AND NOT EXISTS (SELECT 1 FROM summaries newer WHERE "
                        + (
                            "EXISTS (SELECT 1 FROM world_records wn JOIN world_records ws ON ws.world_id=wn.world_id WHERE wn.kind='summaries' AND ws.kind='summaries' AND wn.record_id=CAST(newer.id AS TEXT) AND ws.record_id=CAST(s.id AS TEXT))"
                            if self.world_id is not None
                            else "newer.provider=s.provider"
                        )
                        + " AND newer.period=s.period "
                        "AND newer.period_start=s.period_start AND newer.version>s.version) "
                        if latest_only
                        else ""
                    )
                    + "ORDER BY s.period_start DESC,s.id DESC LIMIT ?",
                    (self.scope_value(provider), limit),
                )
            ]

    def consolidate(self, provider: str, period: str = "day") -> dict[str, Any] | None:
        expression = period_expression(period)  # Only fixed trusted SQL expressions.
        watermark_key = f"memory_watermark:{self.scope_value(provider)}:{period}"
        latest = None
        with self.transaction() as db:
            watermark = self.get(db, watermark_key) or 0
            cutoff = db.execute(
                "SELECT coalesce(max(id),0) FROM events WHERE " + self.scope("events", provider),
                (self.scope_value(provider),),
            ).fetchone()[0]
            if cutoff <= watermark:
                return None
            buckets = [
                row[0]
                for row in db.execute(
                    f"SELECT DISTINCT {expression} AS bucket FROM events "
                    "WHERE "
                    + self.scope("events", provider)
                    + " AND id>? AND id<=? ORDER BY bucket",
                    (self.scope_value(provider), watermark, cutoff),
                )
            ]
            for start in buckets:
                if start is None:
                    raise ValueError("Cannot consolidate an event with an invalid timestamp")
                end = period_end(start, period)
                events = db.execute(
                    "SELECT id,kind,title,detail,metadata FROM events "
                    "WHERE "
                    + self.scope("events", provider)
                    + " AND date(created_at)>=? AND date(created_at)<? AND id<=? "
                    "ORDER BY id",
                    (self.scope_value(provider), start, end, cutoff),
                )
                digest = extract_digest(events, start, period)
                ids = digest["source_event_ids"]
                if not ids:
                    continue
                prior = (
                    db.execute(
                        "SELECT max(version) FROM summaries WHERE "
                        + self.scope("summaries", provider)
                        + " AND period=? AND period_start=?",
                        (self.scope_value(provider), period, start),
                    ).fetchone()[0]
                    or 0
                )
                cur = db.execute(
                    "INSERT INTO summaries(provider,period,period_start,period_end,version,"
                    "source_cutoff,source_count,created_at,payload) VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        provider,
                        period,
                        start,
                        end,
                        prior + 1,
                        max(ids),
                        len(ids),
                        now(),
                        json.dumps(digest, ensure_ascii=False),
                    ),
                )
                assert cur.lastrowid is not None
                self.tag(db, "summaries", cur.lastrowid, provider)
                latest = self._summary(
                    db.execute("SELECT * FROM summaries WHERE id=?", (cur.lastrowid,)).fetchone()
                )
            self.set(db, watermark_key, cutoff)
        return latest

    def search(self, query: str, provider: str | None = None) -> list[dict[str, Any]]:
        # Quoted terms prevent the user's input from becoming FTS query syntax.
        terms = [term for term in query.split() if term.strip()][:12]
        if not terms:
            return []
        expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        with self.transaction() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT e.* FROM event_search s JOIN events e ON e.id=s.rowid "
                    "WHERE event_search MATCH ?"
                    + (
                        " AND " + self.scope("events", provider, "e", system=True)
                        if provider
                        else ""
                    )
                    + " ORDER BY rank LIMIT 30",
                    (expression, self.scope_value(provider)) if provider else (expression,),
                )
            ]
