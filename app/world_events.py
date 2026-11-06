"""Small ambient happenings around the character, derived from the clock.

The world was otherwise silent between visitor messages, which pushed the
character towards writing only about its own records. These events are cheap,
deterministic for a given world and hour, and carry no claims about the
character itself: they describe surroundings it may notice or ignore.
"""

import hashlib
import random
from datetime import datetime, timedelta, timezone
from typing import Any

LOCAL = timezone(timedelta(hours=2))  # the character's room keeps Kyiv winter time

WEATHER = {
    "winter": ["снег", "оттепель и капель", "мороз и ясное небо", "метель", "серый туман"],
    "spring": ["тёплый дождь", "ветер и быстрые облака", "солнце", "гроза вдали", "туман"],
    "summer": ["жара", "короткий ливень", "душный вечер", "ясное небо", "ветер с запахом травы"],
    "autumn": ["моросящий дождь", "листопад", "холодное солнце", "туман", "сильный ветер"],
}

HAPPENINGS = [
    "за окном пролетела стая птиц",
    "где-то внизу долго лаяла собака",
    "в комнате замигала лампа и снова выровнялась",
    "растение на подоконнике выпустило новый лист",
    "по стеклу ползёт капля, обходя пыль",
    "из соседнего окна слышна музыка, мелодию не разобрать",
    "на подоконник села синица и улетела",
    "в комнате стало заметно прохладнее",
    "часы на стене отстают на пару минут",
    "в стопке на столе нашлась чистая тетрадь",
    "по улице проехала машина с громкой музыкой",
    "небо на закате окрасилось в неожиданно яркий цвет",
    "в коридоре скрипнула половица",
    "кто-то внизу уронил что-то стеклянное",
]


def _season(month: int) -> str:
    return {
        12: "winter",
        1: "winter",
        2: "winter",
        3: "spring",
        4: "spring",
        5: "spring",
        6: "summer",
        7: "summer",
        8: "summer",
    }.get(month, "autumn")


def _part_of_day(hour: int) -> str:
    if 5 <= hour < 11:
        return "утро"
    if 11 <= hour < 17:
        return "день"
    if 17 <= hour < 23:
        return "вечер"
    return "ночь"


def _rng(world_id: str, *parts: object) -> random.Random:
    seed = hashlib.sha256("|".join([world_id, *map(str, parts)]).encode()).digest()
    return random.Random(int.from_bytes(seed[:8], "big"))


def world_events(
    now: datetime, world_id: str, library: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    local = now.astimezone(LOCAL)
    season = _season(local.month)
    # Weather changes every four hours, happenings every hour.
    weather_rng = _rng(world_id, "weather", local.date(), local.hour // 4)
    hour_rng = _rng(world_id, "hour", local.date(), local.hour)
    events: dict[str, Any] = {
        "local_time": local.strftime("%H:%M"),
        "part_of_day": _part_of_day(local.hour),
        "season": {"winter": "зима", "spring": "весна", "summer": "лето", "autumn": "осень"}[
            season
        ],
        "weather": weather_rng.choice(WEATHER[season]),
        "happenings": [],
    }
    if hour_rng.random() < 0.6:
        events["happenings"].append(hour_rng.choice(HAPPENINGS))
    if library and hour_rng.random() < 0.35:
        found = hour_rng.choice(library)
        title = str(found.get("title", ""))[:120]
        if title:
            events["happenings"].append(
                f"на полке попалась на глаза книга «{title}» (source_id {found.get('id')})"
            )
    return events
