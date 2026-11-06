"""The character's sense of time: local clock, part of day and season.

Earlier versions also invented weather and small random happenings; those were
game-like stage props rather than experience, so only real time remains.
"""

from datetime import datetime, timedelta, timezone
from typing import Any

LOCAL = timezone(timedelta(hours=2))  # the character's room keeps Kyiv winter time


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "зима"
    if month in (3, 4, 5):
        return "весна"
    if month in (6, 7, 8):
        return "лето"
    return "осень"


def _part_of_day(hour: int) -> str:
    if 5 <= hour < 11:
        return "утро"
    if 11 <= hour < 17:
        return "день"
    if 17 <= hour < 23:
        return "вечер"
    return "ночь"


def world_events(
    now: datetime, world_id: str = "", library: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    local = now.astimezone(LOCAL)
    return {
        "local_time": local.strftime("%H:%M"),
        "weekday": [
            "понедельник",
            "вторник",
            "среда",
            "четверг",
            "пятница",
            "суббота",
            "воскресенье",
        ][local.weekday()],
        "date": local.date().isoformat(),
        "part_of_day": _part_of_day(local.hour),
        "season": _season(local.month),
    }
