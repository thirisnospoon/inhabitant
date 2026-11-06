"""Stable dataset ownership, kept separately from immutable provider provenance."""

import re
import sqlite3

TABLES = ("events", "projects", "messages", "engagements", "summaries", "library_sources")


def validate_world(world_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,99}", world_id):
        raise ValueError("World ID must be a stable 1..100 character identifier")
    return world_id


def record_expression(table: str, alias: str = "") -> str:
    if table not in TABLES:
        raise ValueError("Unknown world record kind")
    prefix = alias + "." if alias else ""
    if table == "engagements":
        return f"{prefix}topic||char(31)||{prefix}provider"
    return f"CAST({prefix}id AS TEXT)"


def migrate(db: sqlite3.Connection) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS world_records (
        kind TEXT NOT NULL,record_id TEXT NOT NULL,world_id TEXT NOT NULL,
        PRIMARY KEY(kind,record_id))""")
    db.execute("CREATE INDEX IF NOT EXISTS world_lookup ON world_records(world_id,kind,record_id)")
    for table in TABLES:
        db.execute(
            f"INSERT OR IGNORE INTO world_records(kind,record_id,world_id) "
            f"SELECT ?,{record_expression(table)},'legacy:'||provider FROM {table}",
            (table,),
        )


def tag(db: sqlite3.Connection, table: str, record_id: str | int, world_id: str) -> None:
    if table not in TABLES:
        raise ValueError("Unknown world record kind")
    existing = db.execute(
        "SELECT world_id FROM world_records WHERE kind=? AND record_id=?", (table, str(record_id))
    ).fetchone()
    if existing and existing[0] != world_id:
        raise ValueError("Cannot move a record between worlds")
    db.execute(
        "INSERT OR IGNORE INTO world_records(kind,record_id,world_id) VALUES (?,?,?)",
        (table, str(record_id), world_id),
    )
