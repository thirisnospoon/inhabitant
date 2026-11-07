"""Deterministic extractive digests. Originals remain the authoritative evidence."""

import json
from collections import Counter
from datetime import date, timedelta
from typing import Any


def period_expression(period: str) -> str:
    if period == "day":
        return "date(created_at)"
    if period == "week":
        return "date(created_at, 'weekday 0', '-6 days')"
    raise ValueError("Memory period must be day or week")


def period_end(start: str, period: str) -> str:
    return (date.fromisoformat(start) + timedelta(days=1 if period == "day" else 7)).isoformat()


def extract_digest(events: Any, start: str, period: str) -> dict[str, Any]:
    """Copy observed event excerpts; never infer traits, feelings, or unseen activity."""
    sources = []
    counts: Counter[str] = Counter()
    projects: set[str] = set()
    artifact_kinds: Counter[str] = Counter()
    observed = []
    for event in events:
        sources.append(event["id"])
        counts[event["kind"]] += 1
        try:
            metadata = json.loads(event["metadata"])
        except (TypeError, ValueError):
            metadata = {}
        project = metadata.get("project_id") if isinstance(metadata, dict) else None
        if isinstance(project, str) and project:
            projects.add(project)
        artifact_kind = (
            metadata.get("artifact_kind", "note") if isinstance(metadata, dict) else "note"
        )
        epistemic = (
            metadata.get("epistemic", "unknown") if isinstance(metadata, dict) else "unknown"
        )
        if event["kind"] == "write":
            artifact_kinds[artifact_kind] += 1
        if event["kind"] in {
            "write",
            "read",
            "read_source",
            "fetch_source",
            "plan_project",
            "rest",
            "reflect",
            "finish",
            "sleep",
            "search_web",
        }:
            observed.append(
                {
                    "event_id": event["id"],
                    "kind": event["kind"],
                    "title": event["title"][:300],
                    "excerpt": event["detail"][:600],
                    "excerpt_truncated": len(event["detail"]) > 600,
                    "artifact_kind": artifact_kind,
                    "epistemic": epistemic,
                }
            )
            observed = observed[-8:]
    labels = {
        "write": "записи",
        "read": "чтение",
        "read_source": "чтение внешних источников",
        "fetch_source": "получение источников, ещё не чтение",
        "plan_project": "планы, не выполненные шаги",
        "rest": "отдых",
        "reflect": "гипотезы",
        "finish": "завершения",
        "sleep": "сон",
        "search_web": "поиск",
        "chat": "ответы",
        "conversation": "сообщения",
        "intention": "намерения",
        "error": "неудачные попытки",
    }
    detail = (
        f"{'День' if period == 'day' else 'Неделя'} {start}: записано событий {len(sources)}. "
        + ", ".join(f"{labels.get(kind, kind)}: {count}" for kind, count in sorted(counts.items()))
    )
    if observed:
        epistemic_labels = {
            "fiction": "вымысел",
            "hypothesis": "гипотеза",
            "design_not_executed": "неисполненный замысел",
            "authored_text": "авторский текст",
            "artifact": "артефакт",
            "observation": "наблюдение",
            "event": "событие",
            "unknown": "статус не указан",
        }
        detail += "\n" + "\n".join(
            f"#{entry['event_id']} [{epistemic_labels.get(entry['epistemic'], entry['epistemic'])}] {entry['title']}: {entry['excerpt']}"
            for entry in observed
        )
    return {
        "source_event_ids": sources,
        "counts": dict(counts),
        "project_ids": sorted(projects),
        "artifact_kinds": dict(artifact_kinds),
        "observed_activity": observed,
        "detail": detail,
        "epistemic": "extractive_index_not_personality_or_new_events",
    }
