"""Explicit project intentions and immutable snapshots; plans are not achievements."""

import json
import sqlite3
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.security import reject_credentials

PlanItem = Annotated[str, Field(min_length=1, max_length=300)]


class ProjectPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    goal: str = Field(min_length=1, max_length=1000)
    steps: list[PlanItem] = Field(default_factory=list, max_length=8)
    next_step: str = Field(default="", max_length=500)
    open_questions: list[PlanItem] = Field(default_factory=list, max_length=8)
    pause_reason: str = Field(default="", max_length=500)
    status: Literal["active", "paused"] = "active"

    @model_validator(mode="after")
    def meaningful_plan(self) -> Self:
        if not self.goal.strip() or any(
            not item.strip() for item in self.steps + self.open_questions
        ):
            raise ValueError("Project intentions must contain non-whitespace text")
        if self.status == "paused" and not self.pause_reason.strip():
            raise ValueError("A paused project needs an explicit reason")
        if self.status == "active" and self.pause_reason:
            raise ValueError("An active project cannot have a current pause reason")
        reject_credentials(
            self.goal, *self.steps, self.next_step, *self.open_questions, self.pause_reason
        )
        return self


def migrate(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS project_versions (
        id INTEGER PRIMARY KEY,project_id TEXT NOT NULL,version INTEGER NOT NULL,
        provider TEXT NOT NULL,created_at TEXT NOT NULL,change_kind TEXT NOT NULL,
        title TEXT NOT NULL,content TEXT NOT NULL,status TEXT NOT NULL,plan TEXT,
        source_event_id INTEGER,operation_id TEXT NOT NULL UNIQUE,
        provenance TEXT NOT NULL,UNIQUE(project_id,version))""")
    db.execute(
        "CREATE INDEX IF NOT EXISTS project_version_lookup ON project_versions(project_id,version DESC)"
    )
    # A legacy snapshot is the current saved artifact, not a reconstruction of
    # earlier versions or an inferred plan. Original rows remain unchanged.
    for project in db.execute("SELECT * FROM projects").fetchall():
        if db.execute(
            "SELECT 1 FROM project_versions WHERE project_id=?", (project["id"],)
        ).fetchone():
            continue
        source = db.execute(
            "SELECT e.id FROM events e WHERE e.kind='write' AND json_extract(e.metadata,'$.project_id')=? "
            "AND EXISTS (SELECT 1 FROM world_records we JOIN world_records wp ON wp.world_id=we.world_id "
            "WHERE we.kind='events' AND we.record_id=CAST(e.id AS TEXT) AND wp.kind='projects' AND wp.record_id=?) "
            "ORDER BY e.id DESC LIMIT 1",
            (project["id"], project["id"]),
        ).fetchone()
        snapshot(
            db,
            project["id"],
            project["provider"],
            "migration",
            f"migration-project:{project['id']}",
            source[0] if source else None,
            provenance="legacy_current_state_snapshot; prior versions unavailable",
        )
    for operation in ("UPDATE", "DELETE"):
        db.execute(
            f"CREATE TRIGGER IF NOT EXISTS project_version_no_{operation.lower()} "
            f"BEFORE {operation} ON project_versions BEGIN "
            "SELECT RAISE(ABORT,'Project versions are immutable'); END"
        )


def snapshot(
    db: sqlite3.Connection,
    project_id: str,
    provider: str,
    change_kind: str,
    operation_id: str,
    source_event_id: int | None,
    plan: dict[str, Any] | None = None,
    *,
    provenance: str = "committed_controller_result",
) -> int:
    project = db.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
    if project is None:
        raise ValueError("Cannot snapshot an unknown project")
    prior = db.execute(
        "SELECT version,plan FROM project_versions WHERE project_id=? ORDER BY version DESC LIMIT 1",
        (project_id,),
    ).fetchone()
    version = prior["version"] + 1 if prior else 1
    payload = (
        json.dumps(plan, ensure_ascii=False)
        if plan is not None
        else (prior["plan"] if prior else None)
    )
    db.execute(
        "INSERT INTO project_versions(project_id,version,provider,created_at,change_kind,title,content,status,plan,source_event_id,operation_id,provenance) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            project_id,
            version,
            provider,
            datetime.now(UTC).isoformat(),
            change_kind,
            project["title"],
            project["content"],
            project["status"],
            payload,
            source_event_id,
            operation_id,
            provenance,
        ),
    )
    return version


def passport(db: sqlite3.Connection, project_id: str) -> dict[str, Any] | None:
    row = db.execute(
        "SELECT version,plan,source_event_id,operation_id,provider,status FROM project_versions WHERE project_id=? ORDER BY version DESC LIMIT 1",
        (project_id,),
    ).fetchone()
    if row is None or row["plan"] is None:
        return None
    origin = db.execute(
        "SELECT version,source_event_id,operation_id,provider FROM project_versions WHERE project_id=? AND change_kind='plan_project' ORDER BY version DESC LIMIT 1",
        (project_id,),
    ).fetchone()
    return {
        **json.loads(row["plan"]),
        "status": row["status"],
        "project_version": row["version"],
        "plan_version": origin["version"] if origin else None,
        "source_event_id": origin["source_event_id"] if origin else None,
        "operation_id": origin["operation_id"] if origin else None,
        "provider": origin["provider"] if origin else None,
        "epistemic": "project_intentions_not_completed_steps",
    }


def context_passport(plan: dict[str, Any]) -> dict[str, Any]:
    def excerpt(text: str, size: int) -> str:
        return text.encode("utf-8")[:size].decode("utf-8", errors="ignore")

    result = {
        **plan,
        "goal": excerpt(plan["goal"], 200),
        "next_step": excerpt(plan["next_step"], 200),
        "steps": [excerpt(step, 120) for step in plan["steps"][:2]],
        "open_questions": [excerpt(question, 100) for question in plan["open_questions"][:2]],
        "pause_reason": excerpt(plan["pause_reason"], 140),
        "excerpt_truncated": True,
    }
    return result


def version_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["plan"] = json.loads(result["plan"]) if result["plan"] is not None else None
    return result
