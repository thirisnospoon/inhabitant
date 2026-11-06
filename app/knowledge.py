"""Source-backed, revisable assertions. Recording an assertion never verifies it."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.security import reject_credentials

if TYPE_CHECKING:
    from app.storage import Store

KnowledgeKind = Literal["claim", "hypothesis", "procedure"]
KnowledgeStatus = Literal["tentative", "contested", "retracted"]


class KnowledgeError(ValueError):
    """A fixed local diagnostic with no original source content."""


class VersionConflict(KnowledgeError):
    pass


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["event", "source"]
    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")


class KnowledgeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)
    kind: KnowledgeKind = "claim"
    confidence: Annotated[float, Field(ge=0, le=1)] = 0.5
    status: KnowledgeStatus = "tentative"
    source_refs: list[SourceRef] = Field(min_length=1, max_length=16)
    privacy: Literal["private", "public"] = "private"
    allow_cloud: bool = False

    @model_validator(mode="after")
    def valid_content(self) -> Self:
        if not self.title.strip() or not self.body.strip():
            raise ValueError("Knowledge requires non-whitespace text")
        reject_credentials(self.title, self.body)
        if len({(ref.kind, ref.id) for ref in self.source_refs}) != len(self.source_refs):
            raise ValueError("Source references must be unique")
        return self


def migrate(db: sqlite3.Connection) -> None:
    """Run inside the host migration transaction; never changes user_version."""
    db.execute("""CREATE TABLE IF NOT EXISTS knowledge_records (
        id TEXT PRIMARY KEY,world_id TEXT NOT NULL,created_at TEXT NOT NULL,
        created_by_provider TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS knowledge_versions (
        id INTEGER PRIMARY KEY,knowledge_id TEXT NOT NULL,version INTEGER NOT NULL,
        previous_version INTEGER,corrects_version INTEGER,correction_reason TEXT NOT NULL,
        title TEXT NOT NULL,body TEXT NOT NULL,kind TEXT NOT NULL,
        confidence REAL NOT NULL CHECK(confidence>=0 AND confidence<=1),status TEXT NOT NULL,
        epistemic TEXT NOT NULL,privacy TEXT NOT NULL CHECK(privacy IN ('private','public')),
        allow_cloud INTEGER NOT NULL CHECK(allow_cloud IN (0,1)),
        source_refs TEXT NOT NULL,source_assessment TEXT NOT NULL,
        created_at TEXT NOT NULL,provider TEXT NOT NULL,operation_id TEXT NOT NULL UNIQUE,
        UNIQUE(knowledge_id,version),FOREIGN KEY(knowledge_id) REFERENCES knowledge_records(id))""")
    db.execute("CREATE INDEX IF NOT EXISTS knowledge_world ON knowledge_records(world_id,id)")
    db.execute(
        "CREATE INDEX IF NOT EXISTS knowledge_latest ON knowledge_versions(knowledge_id,version DESC)"
    )
    for table in ("knowledge_records", "knowledge_versions"):
        for operation in ("UPDATE", "DELETE"):
            db.execute(
                f"CREATE TRIGGER IF NOT EXISTS {table}_no_{operation.lower()} "
                f"BEFORE {operation} ON {table} BEGIN "
                "SELECT RAISE(ABORT,'Knowledge originals and versions are immutable'); END"
            )


class KnowledgeStore:
    """One current world; adapter names are provenance, never ownership."""

    def __init__(self, store: Store, provider: str):
        if not provider or len(provider) > 100:
            raise KnowledgeError("Invalid knowledge provider provenance")
        self.store = store
        self.provider = provider
        self.world_id = store.owner(provider)

    @staticmethod
    def _operation(value: str | None) -> str:
        value = value or str(uuid4())
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,120}", value):
            raise KnowledgeError("Invalid knowledge operation identifier")
        reject_credentials(value)
        return value

    @staticmethod
    def _identifier(ref: SourceRef) -> str | int:
        if ref.kind == "source":
            return ref.id
        if not ref.id.isdecimal() or not 1 <= int(ref.id) <= 9223372036854775807:
            raise KnowledgeError("Knowledge source is missing or belongs to another world")
        return int(ref.id)

    @contextmanager
    def _write(self, db: sqlite3.Connection | None) -> Iterator[sqlite3.Connection]:
        if db is None:
            with self.store.transaction() as connection:
                yield connection
            return
        if not db.in_transaction:
            raise KnowledgeError("Shared knowledge writes require an active controller transaction")
        savepoint = "knowledge_" + uuid4().hex
        db.execute(f"SAVEPOINT {savepoint}")
        try:
            yield db
        except BaseException:
            db.execute(f"ROLLBACK TO {savepoint}")
            db.execute(f"RELEASE {savepoint}")
            raise
        else:
            db.execute(f"RELEASE {savepoint}")

    def _assessment(self, db: sqlite3.Connection, refs: list[SourceRef]) -> dict[str, Any]:
        privacy, allow_cloud = "public", True
        qualifiers: set[str] = set()
        visited: set[tuple[str, str]] = set()
        active: set[tuple[str, str]] = set()

        def restrict_private() -> None:
            nonlocal privacy
            privacy = "private"

        def unresolved() -> None:
            nonlocal allow_cloud
            allow_cloud = False
            restrict_private()
            qualifiers.add("unresolved_or_cyclic_dependency")

        def inspect(ref: SourceRef, depth: int = 0, *, direct: bool = False) -> None:
            nonlocal allow_cloud
            key = (ref.kind, ref.id)
            if key in active or depth > 8 or len(visited) >= 64:
                unresolved()
                return
            if key in visited:
                return
            table = "events" if ref.kind == "event" else "library_sources"
            try:
                identifier = self._identifier(ref)
            except KnowledgeError:
                if direct:
                    raise
                unresolved()
                return
            row = db.execute(
                f"SELECT * FROM {table} WHERE id=? AND " + self.store.scope(table, self.provider),
                (identifier, self.store.scope_value(self.provider)),
            ).fetchone()
            if row is None:
                if direct:
                    raise KnowledgeError("Knowledge source is missing or belongs to another world")
                unresolved()
                return
            visited.add(key)
            active.add(key)
            if ref.kind == "source":
                if row["privacy"] != "public":
                    restrict_private()
                allow_cloud = allow_cloud and bool(row["allow_cloud"])
                qualifiers.add("external_source_unverified")
            else:
                try:
                    metadata = json.loads(row["metadata"])
                    if not isinstance(metadata, dict):
                        raise TypeError("Non-object metadata")
                except (ValueError, TypeError):
                    metadata = {}
                    unresolved()
                if metadata.get("privacy", "private") != "public":
                    restrict_private()
                if "allow_cloud" in metadata:
                    allow_cloud = allow_cloud and metadata["allow_cloud"] is True
                # Historical events are private but already covered by the user's
                # existing OpenAI consent. Explicit and inherited restrictions win.
                epistemic = metadata.get("epistemic")
                artifact_kind = metadata.get("artifact_kind")
                if epistemic == "fiction" or artifact_kind == "fiction":
                    qualifiers.add("fiction_not_biography")
                if epistemic == "design_not_executed" or artifact_kind == "design":
                    qualifiers.add("design_not_executed")
                if (
                    row["kind"] in {"intention", "plan_project"}
                    or epistemic == "project_intentions_not_completed_steps"
                ):
                    qualifiers.add("intention_not_completed_action")
                if row["kind"] == "finish":
                    qualifiers.add("project_closed_not_proof_all_steps_completed")
                if row["kind"] in {"write", "reflect", "chat"}:
                    qualifiers.add("model_authored_unverified")
                if row["kind"] == "conversation":
                    qualifiers.add("self_report_not_independent_evidence")
                if epistemic == "external_source_unverified" or row["kind"] in {
                    "fetch_source",
                    "read_source",
                    "source_added",
                }:
                    qualifiers.add("external_source_unverified")

                def dependency(kind: Literal["event", "source"], value: Any) -> None:
                    if not isinstance(value, (str, int)) or isinstance(value, bool):
                        unresolved()
                        return
                    try:
                        child = SourceRef(kind=kind, id=str(value))
                    except ValueError:
                        unresolved()
                        return
                    inspect(child, depth + 1)

                for field in ("source_id",):
                    if field in metadata:
                        dependency("source", metadata[field])
                if "source_import_event_id" in metadata:
                    dependency("event", metadata["source_import_event_id"])
                if "source_event_ids" in metadata:
                    ids = metadata["source_event_ids"]
                    if not isinstance(ids, list) or len(ids) > 32:
                        unresolved()
                    else:
                        for value in ids:
                            dependency("event", value)
                if "source_ids" in metadata:
                    ids = metadata["source_ids"]
                    if not isinstance(ids, list) or len(ids) > 32:
                        unresolved()
                    else:
                        for value in ids:
                            dependency("source", value)
                if "source_refs" in metadata:
                    source_refs = metadata["source_refs"]
                    if not isinstance(source_refs, list) or len(source_refs) > 32:
                        unresolved()
                    else:
                        for item in source_refs:
                            try:
                                reference = SourceRef.model_validate(item)
                            except ValueError:
                                unresolved()
                                continue
                            inspect(reference, depth + 1)
                if "knowledge_id" in metadata:
                    knowledge_id = metadata["knowledge_id"]
                    version = metadata.get("knowledge_version", metadata.get("version"))
                    if (
                        not isinstance(knowledge_id, str)
                        or type(version) is not int
                        or not 1 <= version <= 9223372036854775807
                    ):
                        unresolved()
                    else:
                        knowledge = self._row(db, knowledge_id, version)
                        if knowledge is None:
                            unresolved()
                        else:
                            if knowledge["privacy"] != "public":
                                restrict_private()
                            allow_cloud = allow_cloud and bool(knowledge["allow_cloud"])
                            qualifiers.add("recorded_assertion_not_verified")
                            qualifiers.update(
                                json.loads(knowledge["source_assessment"])["qualifiers"]
                            )
                            for item in json.loads(knowledge["source_refs"]):
                                inspect(SourceRef(**item), depth + 1)
                project_id = metadata.get("project_id")
                if project_id and row["kind"] not in {"write", "plan_project"}:
                    if not isinstance(project_id, str):
                        unresolved()
                        active.remove(key)
                        return
                    project = db.execute(
                        "SELECT id FROM projects WHERE id=? AND "
                        + self.store.scope("projects", self.provider),
                        (project_id, self.store.scope_value(self.provider)),
                    ).fetchone()
                    if project is None:
                        unresolved()
                    else:
                        origins = db.execute(
                            "SELECT id FROM events WHERE id<? AND kind IN ('write','plan_project') "
                            "AND json_valid(metadata) AND json_extract(metadata,'$.project_id')=? AND "
                            + self.store.scope("events", self.provider)
                            + " ORDER BY id DESC LIMIT 65",
                            (row["id"], project_id, self.store.scope_value(self.provider)),
                        ).fetchall()
                        if not origins or len(origins) > 64:
                            unresolved()
                        for origin in origins[:64]:
                            dependency("event", origin["id"])
            active.remove(key)

        # Validate every explicit reference even if an earlier dependency graph
        # exhausts the traversal budget. Missing direct evidence is never accepted.
        for ref in refs:
            table = "events" if ref.kind == "event" else "library_sources"
            identifier = self._identifier(ref)
            if (
                db.execute(
                    f"SELECT id FROM {table} WHERE id=? AND "
                    + self.store.scope(table, self.provider),
                    (identifier, self.store.scope_value(self.provider)),
                ).fetchone()
                is None
            ):
                raise KnowledgeError("Knowledge source is missing or belongs to another world")
        for ref in refs:
            inspect(ref, direct=True)
        return {
            "privacy": privacy,
            "allow_cloud": allow_cloud,
            "qualifiers": sorted(qualifiers),
            "sources_checked": len(visited),
            "verification": "not_verified_by_recording",
        }

    def _row(
        self, db: sqlite3.Connection, knowledge_id: str, version: int | None = None
    ) -> sqlite3.Row | None:
        row = db.execute(
            "SELECT v.*,r.world_id,r.created_by_provider,"
            "(SELECT max(latest.version) FROM knowledge_versions latest WHERE latest.knowledge_id=v.knowledge_id) AS current_version "
            "FROM knowledge_versions v "
            "JOIN knowledge_records r ON r.id=v.knowledge_id WHERE r.id=? AND r.world_id=?"
            + (" AND v.version=?" if version is not None else " ORDER BY v.version DESC LIMIT 1"),
            (knowledge_id, self.world_id, version)
            if version is not None
            else (knowledge_id, self.world_id),
        ).fetchone()
        return cast(sqlite3.Row | None, row)

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["source_refs"] = json.loads(result["source_refs"])
        result["source_assessment"] = json.loads(result["source_assessment"])
        result["allow_cloud"] = bool(result["allow_cloud"])
        result["verified"] = False
        result["is_current"] = result["version"] == result["current_version"]
        result["superseded_by_version"] = (
            None if result["is_current"] else result["current_version"]
        )
        return result

    def _append(
        self,
        db: sqlite3.Connection,
        knowledge_id: str,
        value: KnowledgeInput,
        prior: sqlite3.Row | None,
        corrects_version: int | None,
        correction_reason: str,
        operation_id: str,
    ) -> dict[str, Any]:
        assessment = self._assessment(db, value.source_refs)
        privacy = (
            "private"
            if value.privacy == "private" or assessment["privacy"] == "private"
            else "public"
        )
        allow_cloud = value.allow_cloud and assessment["allow_cloud"]
        if prior is not None:
            # A correction cannot silently declassify knowledge derived earlier
            # from private material or discard its epistemic caveats.
            privacy = "private" if prior["privacy"] == "private" else privacy
            allow_cloud = allow_cloud and bool(prior["allow_cloud"])
            previous_assessment = json.loads(prior["source_assessment"])
            assessment["qualifiers"] = sorted(
                set(assessment["qualifiers"]) | set(previous_assessment["qualifiers"])
            )
        assessment["privacy"], assessment["allow_cloud"] = privacy, bool(allow_cloud)
        version = prior["version"] + 1 if prior is not None else 1
        db.execute(
            "INSERT INTO knowledge_versions(knowledge_id,version,previous_version,corrects_version,correction_reason,"
            "title,body,kind,confidence,status,epistemic,privacy,allow_cloud,source_refs,source_assessment,created_at,provider,operation_id) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                knowledge_id,
                version,
                prior["version"] if prior else None,
                corrects_version,
                correction_reason,
                value.title.strip(),
                value.body,
                value.kind,
                value.confidence,
                value.status,
                {
                    "claim": "unverified_claim",
                    "hypothesis": "hypothesis",
                    "procedure": "unexecuted_procedure",
                }[value.kind],
                privacy,
                int(allow_cloud),
                json.dumps([ref.model_dump() for ref in value.source_refs]),
                json.dumps(assessment, ensure_ascii=False),
                datetime.now(UTC).isoformat(),
                self.provider,
                operation_id,
            ),
        )
        row = self._row(db, knowledge_id)
        assert row is not None
        return self._decode(row)

    def create(
        self,
        value: KnowledgeInput,
        *,
        operation_id: str | None = None,
        db: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        knowledge_id = str(uuid4())
        operation = self._operation(operation_id)
        with self._write(db) as connection:
            connection.execute(
                "INSERT INTO knowledge_records(id,world_id,created_at,created_by_provider) VALUES (?,?,?,?)",
                (knowledge_id, self.world_id, datetime.now(UTC).isoformat(), self.provider),
            )
            return self._append(connection, knowledge_id, value, None, None, "", operation)

    def update(
        self,
        knowledge_id: str,
        value: KnowledgeInput,
        *,
        expected_version: int,
        correction_reason: str,
        corrects_version: int | None = None,
        operation_id: str | None = None,
        db: sqlite3.Connection | None = None,
    ) -> dict[str, Any]:
        if type(expected_version) is not int or expected_version < 1:
            raise KnowledgeError("Expected version must be positive")
        if not correction_reason.strip() or len(correction_reason) > 500:
            raise KnowledgeError("A correction requires a bounded explicit reason")
        reject_credentials(correction_reason)
        operation = self._operation(operation_id)
        with self._write(db) as connection:
            prior = self._row(connection, knowledge_id)
            if prior is None:
                raise KnowledgeError("Knowledge record is missing or belongs to another world")
            if prior["version"] != expected_version:
                raise VersionConflict("Knowledge changed since the expected version")
            corrected = expected_version if corrects_version is None else corrects_version
            if (
                type(corrected) is not int
                or corrected < 1
                or corrected > expected_version
                or self._row(connection, knowledge_id, corrected) is None
            ):
                raise KnowledgeError("The corrected original version does not exist")
            return self._append(
                connection, knowledge_id, value, prior, corrected, correction_reason, operation
            )

    def get(
        self, knowledge_id: str, *, version: int | None = None, for_model: bool = False
    ) -> dict[str, Any] | None:
        if version is not None and (
            type(version) is not int or not 1 <= version <= 9223372036854775807
        ):
            raise KnowledgeError("Knowledge version must be a bounded positive integer")
        with self.store.transaction() as db:
            row = self._row(db, knowledge_id, version)
            if row is None or (for_model and not row["allow_cloud"]):
                return None
            if for_model:
                try:
                    assessment = self._assessment(
                        db, [SourceRef(**ref) for ref in json.loads(row["source_refs"])]
                    )
                except KnowledgeError:
                    return None
                if not assessment["allow_cloud"]:
                    return None
            return self._decode(row)

    def history(self, knowledge_id: str, *, limit: int = 30) -> list[dict[str, Any]]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise KnowledgeError("Knowledge history limit must be within 1..100")
        with self.store.transaction() as db:
            return [
                self._decode(row)
                for row in db.execute(
                    "SELECT v.*,r.world_id,r.created_by_provider,"
                    "(SELECT max(latest.version) FROM knowledge_versions latest WHERE latest.knowledge_id=v.knowledge_id) AS current_version "
                    "FROM knowledge_versions v "
                    "JOIN knowledge_records r ON r.id=v.knowledge_id WHERE r.id=? AND r.world_id=? "
                    "ORDER BY v.version DESC LIMIT ?",
                    (knowledge_id, self.world_id, limit),
                )
            ]

    def retrieve(
        self, query: str = "", *, for_model: bool = True, limit: int = 8, max_bytes: int = 4000
    ) -> list[dict[str, Any]]:
        if len(query) > 200 or type(limit) is not int or not 1 <= limit <= 20:
            raise KnowledgeError("Knowledge retrieval query or limit exceeds bounds")
        if type(max_bytes) is not int or not 256 <= max_bytes <= 12000:
            raise KnowledgeError("Knowledge retrieval byte limit must be within 256..12000")
        terms = query.split()[:6]
        with self.store.transaction() as db:
            rows = db.execute(
                "SELECT v.knowledge_id FROM knowledge_versions v JOIN knowledge_records r ON r.id=v.knowledge_id "
                "WHERE r.world_id=? AND v.version=(SELECT max(n.version) FROM knowledge_versions n WHERE n.knowledge_id=v.knowledge_id) "
                "AND v.status!='retracted'"
                + (" AND v.allow_cloud=1" if for_model else "")
                + (
                    " AND ("
                    + " OR ".join(
                        "(v.title LIKE ? ESCAPE '\\' OR v.body LIKE ? ESCAPE '\\')" for _ in terms
                    )
                    + ")"
                    if terms
                    else ""
                )
                + " ORDER BY v.id DESC LIMIT 20",
                (
                    self.world_id,
                    *(
                        pattern
                        for term in terms
                        for pattern in (
                            "%"
                            + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                            + "%",
                        )
                        * 2
                    ),
                ),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for candidate in rows:
            row = self.get(candidate["knowledge_id"], for_model=for_model)
            if row is None:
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
                    "privacy",
                    "allow_cloud",
                )
            }
            item.update(
                title=row["title"].encode()[:200].decode(errors="ignore"),
                body=row["body"].encode()[:700].decode(errors="ignore"),
                source_refs=row["source_refs"][:4],
                source_refs_truncated=len(row["source_refs"]) > 4,
                qualifiers=row["source_assessment"]["qualifiers"],
                excerpt_truncated=len(row["body"].encode()) > 700,
                verified=False,
            )
            if (
                len(json.dumps([*result, item], ensure_ascii=False, separators=(",", ":")).encode())
                <= max_bytes
            ):
                result.append(item)
            if len(result) == limit:
                break
        return result
