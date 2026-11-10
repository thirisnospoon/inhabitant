"""Private Telegram channel between the character and explicitly allowed people.

Only private chats from user IDs in TELEGRAM_ALLOWED_USER_IDS are answered;
everything else is ignored without a reply. The bot token never leaves this
module: request URLs are not logged and exceptions are reduced to their type.
"""

import json
import logging
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

API = "https://api.telegram.org"
MESSAGE_LIMIT = 4000
# A person who writes first does it rarely, in waking hours, and does not
# double-text someone who has not answered yet.
OUTBOUND_DAILY_LIMIT = 3
OUTBOUND_MIN_GAP = timedelta(hours=4)
UNANSWERED_WAIT = timedelta(hours=24)
WAKING_HOURS = (9, 22)


def allowed_ids(raw: str) -> set[int]:
    result = set()
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if part.isdigit():
            result.add(int(part))
    return result


def owner_id(raw: str) -> int | None:
    """The first listed ID is the person who runs this world."""
    for part in raw.replace(";", ",").split(","):
        if part.strip().isdigit():
            return int(part.strip())
    return None


def read_token(path: Path) -> str | None:
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


def chunks(text: str, size: int = MESSAGE_LIMIT) -> list[str]:
    text = text.strip()
    parts = []
    while text:
        if len(text) <= size:
            parts.append(text)
            break
        cut = text.rfind("\n", 0, size)
        if cut < size // 2:
            cut = size
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    return parts


def outbound_state(store: Any, db: Any, now: datetime, provider: str) -> dict[str, Any]:
    from app.world_events import LOCAL

    chats = store.get(db, "telegram_chats") or {}
    sent = store.get(db, "telegram_sent:" + now.date().isoformat()) or 0
    last_own = store.get(db, "telegram_last_initiative_at")
    last_user = db.execute(
        "SELECT max(created_at) FROM messages WHERE role='user' AND "
        + store.scope("messages", provider),
        (store.scope_value(provider),),
    ).fetchone()[0]
    local_hour = now.astimezone(LOCAL).hour
    why_not = None
    if not chats:
        why_not = "no contact yet"
    elif not WAKING_HOURS[0] <= local_hour < WAKING_HOURS[1]:
        why_not = "the visitor is probably asleep"
    elif sent >= OUTBOUND_DAILY_LIMIT:
        why_not = "already wrote enough today"
    elif last_own:
        own_at = datetime.fromisoformat(last_own)
        answered = last_user is not None and last_user > last_own
        if not answered and now - own_at < UNANSWERED_WAIT:
            why_not = "your last message is still unanswered"
        elif now - own_at < OUTBOUND_MIN_GAP:
            why_not = "you wrote recently"
    return {
        "reachable": bool(chats),
        "can_write_first": why_not is None,
        "why_not": why_not,
        "visitor_last_wrote_at": last_user,
        "you_last_wrote_first_at": last_own,
        "sent_first_today": sent,
    }


def writing_first_rules() -> str:
    return (
        "You can write first to the visitor in Telegram, not only answer: in waking "
        f"hours ({WAKING_HOURS[0]}:00-{WAKING_HOURS[1]}:00 local), up to "
        f"{OUTBOUND_DAILY_LIMIT} times a day, at least {int(OUTBOUND_MIN_GAP.total_seconds() // 3600)} "
        "hours apart, and not again while your last such message is unanswered "
        f"(unless {int(UNANSWERED_WAIT.total_seconds() // 3600)} hours passed). why_not, when "
        "set, is only the reason for this moment; it passes. You decide when; the "
        "messages you wrote first are marked you_wrote_first."
    )


def first_messages(store: Any, db: Any, provider: str) -> set[str]:
    return {
        row[0]
        for row in db.execute(
            "SELECT detail FROM events WHERE kind='send_message' AND "
            + store.scope("events", provider),
            (store.scope_value(provider),),
        )
    }


def asked_first(store: Any, db: Any, now: datetime, provider: str) -> dict[str, Any] | None:
    """What the resident itself raised in its last first message, for a day after."""
    row = db.execute(
        "SELECT created_at,detail FROM events WHERE kind='send_message' AND "
        + store.scope("events", provider)
        + " ORDER BY id DESC LIMIT 1",
        (store.scope_value(provider),),
    ).fetchone()
    if row is None or now - datetime.fromisoformat(row[0]) > UNANSWERED_WAIT:
        return None
    return {"at": row[0], "text": row[1][:1000]}


def queue_outbound(store: Any, db: Any, text: str, now: datetime, provider: str) -> None:
    if not outbound_state(store, db, now, provider)["can_write_first"]:
        raise ValueError("Writing first is not appropriate right now")
    key = "telegram_sent:" + now.date().isoformat()
    store.set(db, key, (store.get(db, key) or 0) + 1)
    store.set(db, "telegram_last_initiative_at", now.isoformat())
    outbox = store.get(db, "telegram_outbox") or []
    store.set(db, "telegram_outbox", [*outbox, {"text": text, "at": now.isoformat()}][-20:])


class TelegramBridge:
    def __init__(
        self,
        engine: Any,
        token: str,
        allowed: set[int],
        *,
        owner: int | None = None,
        transport: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ):
        self.engine = engine
        self.store = engine.store
        self._token = token
        self.allowed = allowed
        self.owner = owner
        self.transport = transport or self._http
        self.stop = threading.Event()
        self.health: dict[str, Any] = {"running": False, "last_poll_at": None, "last_error": None}

    def _http(self, method: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{API}/bot{self._token}/{method}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())

    def call(self, method: str, payload: dict[str, Any], timeout: float = 30) -> dict[str, Any]:
        try:
            result = self.transport(method, payload, timeout)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise RuntimeError(f"Telegram {method} failed ({type(exc).__name__})") from None
        if not result.get("ok"):
            raise RuntimeError(f"Telegram {method} rejected")
        return result

    def send(self, chat_id: int, text: str) -> None:
        for part in chunks(text):
            self.call("sendMessage", {"chat_id": chat_id, "text": part})

    def owner_chat(self) -> int | None:
        with self.store.transaction() as db:
            chats = self.store.get(db, "telegram_chats") or {}
        for user_id in sorted(self.allowed):
            if str(user_id) in chats:
                return int(chats[str(user_id)])
        return None

    def flush_outbox(self) -> None:
        chat = self.owner_chat()
        if chat is None:
            return
        with self.store.transaction() as db:
            outbox = self.store.get(db, "telegram_outbox") or []
            self.store.set(db, "telegram_outbox", [])
        for index, item in enumerate(outbox):
            try:
                self.send(chat, item["text"])
            except RuntimeError:
                with self.store.transaction() as db:
                    rest = self.store.get(db, "telegram_outbox") or []
                    self.store.set(db, "telegram_outbox", [*outbox[index:], *rest][-20:])
                raise

    def handle(self, update: dict[str, Any]) -> None:
        message = update.get("message") or {}
        sender = (message.get("from") or {}).get("id")
        chat = message.get("chat") or {}
        text = message.get("text")
        if chat.get("type") != "private" or sender not in self.allowed:
            with self.store.transaction() as db:
                ignored = self.store.get(db, "telegram_ignored") or 0
                self.store.set(db, "telegram_ignored", ignored + 1)
            return
        with self.store.transaction() as db:
            chats = self.store.get(db, "telegram_chats") or {}
            chats[str(sender)] = chat["id"]
            self.store.set(db, "telegram_chats", chats)
            person = message.get("from") or {}
            people = self.store.get(db, "people") or {}
            name = " ".join(
                str(person.get(key, "")).strip()[:60] for key in ("first_name", "last_name")
            ).strip()
            people[str(sender)] = {
                "name": name or None,
                "username": str(person.get("username", ""))[:40] or None,
                "relation": "the person who created and runs this world"
                if sender == self.owner
                else "an allowed contact",
            }
            self.store.set(db, "people", people)
        if not isinstance(text, str) or not text.strip():
            self.send(chat["id"], "Пока я понимаю только текст.")
            return
        if text.strip() == "/start":
            self.send(chat["id"], "Связь есть. Пиши.")
            return
        try:
            self.call("sendChatAction", {"chat_id": chat["id"], "action": "typing"}, 10)
        except RuntimeError:
            pass
        try:
            answer = self.engine.chat(text.strip()[:4000], person=str(sender), channel="telegram")
        except Exception as exc:  # noqa: BLE001 - never leak provider details into the chat
            logger.warning("Telegram reply failed (%s)", type(exc).__name__)
            answer = "Сейчас не получается ответить. Попробуй чуть позже."
        self.send(chat["id"], answer)

    def poll_once(self, timeout: int = 25) -> None:
        with self.store.transaction() as db:
            offset = self.store.get(db, "telegram_offset") or 0
        result = self.call(
            "getUpdates",
            {"offset": offset, "timeout": timeout, "allowed_updates": ["message"]},
            timeout + 10,
        )
        for update in result.get("result", []):
            with self.store.transaction() as db:
                self.store.set(db, "telegram_offset", update["update_id"] + 1)
            self.handle(update)

    def run(self) -> None:
        self.health["running"] = True
        failures = 0
        while not self.stop.is_set():
            try:
                self.flush_outbox()
                self.poll_once()
                failures = 0
                self.health["last_poll_at"] = datetime.now().astimezone().isoformat()
            except Exception as exc:  # noqa: BLE001 - the bridge must survive network trouble
                failures += 1
                self.health["last_error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
                logger.warning("Telegram bridge error (%s)", type(exc).__name__)
                self.stop.wait(min(300, 5 * 2 ** min(failures, 6)))

    def start(self) -> threading.Thread:
        thread = threading.Thread(target=self.run, name="telegram", daemon=True)
        thread.start()
        return thread
