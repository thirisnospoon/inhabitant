"""Opt-in public HTTPS research with DNS pinning, host policy, and strict limits."""

import html
import http.client
import ipaddress
import json
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

from pydantic import BaseModel, ConfigDict, Field

from app.security import reject_credentials
from app.storage import Store

AGENT = "DigitalCharacterResearch/0.4"
DEFAULT_HOSTS = [
    "ru.wikipedia.org",
    "en.wikipedia.org",
    "ru.wikisource.org",
    "www.gutenberg.org",
    "arxiv.org",
    "docs.python.org",
    "developers.openai.com",
]
SEARCH_DAILY_LIMIT = 10  # free Wikipedia search; kept small on purpose
SEARCH_LANGUAGES = ("ru", "en")
_DNS_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="public-dns")
_DNS_SLOTS = threading.BoundedSemaphore(2)


FEED_LANG = "ru"
FEED_TZ = timezone(timedelta(hours=2))


def _wiki_url(title: str) -> str:
    return f"https://{FEED_LANG}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}?action=render"


def feed_items(feed: dict[str, Any]) -> list[dict[str, Any]]:
    """At most six short items: featured article, news, most read, on this day."""
    items: list[dict[str, Any]] = []

    def page(kind: str, data: Any, text: str = "") -> None:
        if not isinstance(data, dict):
            return
        title = str((data.get("titles") or {}).get("normalized") or data.get("title") or "")
        if not title:
            return
        summary = text or str(data.get("extract") or data.get("description") or "")
        items.append(
            {
                "kind": kind,
                "title": title[:80],
                "text": html.unescape(re.sub(r"<[^>]+>", "", summary))[:160],
                "url": _wiki_url(title),
            }
        )

    page("featured_article", feed.get("tfa"))
    for story in (feed.get("news") or [])[:3]:
        if isinstance(story, dict) and story.get("links"):
            page("news", story["links"][0], str(story.get("story", "")))
    for article in ((feed.get("mostread") or {}).get("articles") or [])[:4]:
        page("most_read", article)
    for event in (feed.get("onthisday") or [])[:2]:
        if isinstance(event, dict) and event.get("pages"):
            page(
                "on_this_day",
                event["pages"][0],
                f"{event.get('year', '')}: {event.get('text', '')}",
            )
    return items[:6]


def _title_from_path(url: str, host: str) -> str:
    """Readable fallback for title-less pages such as MediaWiki ?action=render."""
    segment = unquote(urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]).replace("_", " ")
    segment = "".join(ch for ch in segment if ch.isprintable()).strip()
    return f"{segment} — {host}" if segment else host


class NetworkDenied(RuntimeError):
    pass


def hosts(policy: dict[str, Any]) -> list[str] | None:
    return None if policy.get("open_web") else policy["allowed_hosts"]


def bounded_dns(host: str, timeout: float) -> list[str]:
    # getaddrinfo cannot be cancelled portably. Bound caller latency and keep at
    # most two unresolved OS lookups; timed-out workers retain their slot.
    if timeout <= 0 or not _DNS_SLOTS.acquire(blocking=False):
        raise NetworkDenied("Публичное DNS-разрешение занято или срок истёк.")

    def resolve():
        try:
            return public_addresses(host)
        finally:
            _DNS_SLOTS.release()

    future = _DNS_POOL.submit(resolve)
    try:
        return future.result(timeout=timeout)
    except FutureTimeout:
        raise NetworkDenied("Истёк срок публичного DNS-разрешения.") from None


class NetworkPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = False
    # open_web: any public HTTPS host (DNS pinning, robots.txt and the known-link
    # rule still apply); allowed_hosts then only seeds the starting pages.
    open_web: bool = False
    allowed_hosts: list[str] = Field(default_factory=lambda: DEFAULT_HOSTS.copy(), max_length=32)
    daily_limit: int = Field(default=20, ge=1, le=100)
    max_bytes: int = Field(default=250000, ge=1024, le=1000000)
    max_text_chars: int = Field(default=45000, ge=1000, le=45000)
    timeout_seconds: int = Field(default=10, ge=1, le=15)


def host_name(value: str) -> str:
    value = value.strip().lower().rstrip(".")
    if not value or any(c in value for c in "/:@\\% "):
        raise NetworkDenied("Нужны точные имена публичных сайтов без URL и портов.")
    try:
        value = value.encode("idna").decode("ascii")
    except UnicodeError:
        raise NetworkDenied("Некорректное имя сайта.") from None
    try:
        ipaddress.ip_address(value)
    except ValueError:
        pass
    else:
        raise NetworkDenied("IP-адреса не разрешены; используйте имя публичного сайта.")
    if (
        not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?", value)
        or "." not in value
        or value.endswith((".local", ".internal", ".localhost", ".test", ".invalid"))
    ):
        raise NetworkDenied("Адрес сайта не разрешён.")
    return value


def checked_url(url: str, allowed_hosts: list[str] | None) -> tuple[str, str]:
    """allowed_hosts=None means any public host (open web mode)."""
    reject_credentials(url)
    if len(url) > 2048 or any(ord(c) < 32 for c in url) or "\\" in url:
        raise NetworkDenied("Некорректный URL.")
    try:
        parts = urlsplit(url)
        host = host_name(parts.hostname or "")
        port = parts.port
    except (ValueError, UnicodeError):
        raise NetworkDenied("Некорректный URL.") from None
    if parts.scheme != "https" or port not in (None, 443) or parts.username or parts.password:
        raise NetworkDenied("Разрешено только публичное HTTPS-чтение без учётных данных.")
    if allowed_hosts is not None and host not in allowed_hosts:
        raise NetworkDenied("Сайт отсутствует в разрешённом списке.")
    sensitive = {
        "token",
        "key",
        "api_key",
        "access_token",
        "authorization",
        "signature",
        "password",
        "passwd",
        "secret",
    }
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key.lower() in sensitive or (
            key.lower() in {"action", "do"}
            and value.lower() in {"edit", "delete", "login", "submit", "save", "logout"}
        ):
            raise NetworkDenied("URL с секретами или действиями записи запрещён.")
    return urlunsplit(("https", host, parts.path or "/", parts.query, "")), host


def public_addresses(host: str) -> list[str]:
    try:
        answers = {item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)}
    except OSError:
        raise NetworkDenied("Не удалось определить адрес публичного сайта.") from None
    if not answers:
        raise NetworkDenied("Публичный адрес сайта не найден.")
    for address in answers:
        ip = ipaddress.ip_address(address)
        if not ip.is_global or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise NetworkDenied(
                "Сеть назначения запрещена: внутренние и служебные адреса недоступны."
            )
    return sorted(answers)


class PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, address: str, timeout: int):
        super().__init__(host, 443, timeout=timeout, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        raw = socket.create_connection((self.address, 443), timeout=self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise


def get_page(url: str, address: str, timeout: int, max_bytes: int) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    parts = urlsplit(url)
    connection = PinnedHTTPS(parts.hostname or "", address, timeout)
    try:
        target = urlunsplit(("", "", parts.path or "/", parts.query, ""))
        connection.request(
            "GET",
            target,
            headers={
                "User-Agent": AGENT,
                "Accept": "text/html,text/plain,application/xhtml+xml",
                "Accept-Encoding": "identity",
                "Connection": "close",
            },
        )
        response = connection.getresponse()
        headers = {key.lower(): value for key, value in response.getheaders()}
        if headers.get("content-encoding", "identity").lower() != "identity":
            raise NetworkDenied("Сжатые ответы не поддерживаются этим ограниченным шлюзом.")
        try:
            if int(headers.get("content-length", "0")) > max_bytes:
                raise NetworkDenied("Страница превышает лимит размера.")
        except ValueError:
            raise NetworkDenied("Некорректный размер ответа сайта.") from None
        chunks = []
        size = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise NetworkDenied("Истёк срок чтения публичной страницы.")
            if connection.sock is not None:
                connection.sock.settimeout(remaining)
            chunk = response.read1(min(16384, max_bytes + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
            if size > max_bytes:
                raise NetworkDenied("Страница превышает лимит размера.")
        body = b"".join(chunks)
        if len(body) > max_bytes:
            raise NetworkDenied("Страница превышает лимит размера.")
        return {"status": response.status, "headers": headers, "body": body}
    except (OSError, http.client.HTTPException, UnicodeError):
        raise NetworkDenied("Публичная страница недоступна или ответ небезопасен.") from None
    finally:
        connection.close()


class PageText(HTMLParser):
    def __init__(self, url: str):
        super().__init__(convert_charrefs=True)
        self.url = url
        self.parts: list[str] = []
        self.title: list[str] = []
        self.links: list[dict[str, str]] = []
        self.skip = 0
        self.in_title = False
        self.active_link: dict[str, str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript", "iframe", "svg"}:
            self.skip += 1
        if tag == "title":
            self.in_title = True
        if tag == "a" and not self.skip and len(self.links) < 60:
            href = dict(attrs).get("href")
            if href and href.startswith(("https://", "/")):
                self.links.append({"url": urljoin(self.url, href), "title": ""})
                self.active_link = self.links[-1]
        if tag in {"p", "div", "h1", "h2", "h3", "li", "br", "section"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "a":
            self.active_link = None
        if tag in {"script", "style", "noscript", "iframe", "svg"} and self.skip:
            self.skip -= 1
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.skip:
            return
        if self.in_title:
            self.title.append(data)
        else:
            self.parts.append(data)
        if self.active_link is not None and data.strip():
            self.active_link["title"] = (self.active_link["title"] + data.strip())[:150]


class WebGateway:
    def __init__(self, store: Store, *, resolver=public_addresses, transport=get_page):
        self.store = store
        self.resolver = resolver
        self.transport = transport

    def policy(self) -> dict[str, Any]:
        with self.store.transaction() as db:
            policy = NetworkPolicy.model_validate(
                self.store.get(db, "network_policy") or {}
            ).model_dump()
            day = datetime.now(UTC).date().isoformat()
            policy["fetches_today"] = self.store.get(db, "network_fetches:" + day) or 0
            policy["searches_today"] = self.store.get(db, "network_searches:" + day) or 0
            policy["search_daily_limit"] = SEARCH_DAILY_LIMIT
            known = self.store.get(db, "network_known_urls") or []
            policy["seed_urls"] = [f"https://{host}/" for host in policy["allowed_hosts"]]
            policy["available_urls"] = [
                item
                for item in known
                if policy["open_web"] or urlsplit(item["url"]).hostname in policy["allowed_hosts"]
            ][-20:]
        return policy

    def set_policy(
        self,
        enabled: bool,
        allowed_hosts: list[str],
        open_web: bool | None = None,
        daily_limit: int | None = None,
    ) -> dict[str, Any]:
        previous = self.policy()
        previous.pop("fetches_today", None)
        previous.pop("searches_today", None)
        previous.pop("search_daily_limit", None)
        previous.pop("seed_urls", None)
        previous.pop("available_urls", None)
        policy = NetworkPolicy.model_validate(
            {
                **previous,
                "enabled": enabled,
                "allowed_hosts": sorted({host_name(host) for host in allowed_hosts}),
                **({} if open_web is None else {"open_web": open_web}),
                **({} if daily_limit is None else {"daily_limit": daily_limit}),
            }
        )
        if policy.enabled and not policy.allowed_hosts:
            raise NetworkDenied("Сначала укажите разрешённые публичные сайты.")
        with self.store.transaction() as db:
            self.store.set(db, "network_policy", policy.model_dump())
            self.store.event(
                db,
                "control",
                "Настройка публичного чтения",
                "Доступ включён." if enabled else "Доступ выключен.",
                provider="system",
            )
        return self.policy()

    def _get(
        self,
        url: str,
        policy: dict[str, Any],
        max_bytes: int | None = None,
        allowed_path: Callable[[str], bool] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        initial_host = urlsplit(url).hostname
        for _ in range(3):
            remaining = (
                policy.get("_deadline", time.monotonic() + policy["timeout_seconds"])
                - time.monotonic()
            )
            if remaining <= 0:
                raise NetworkDenied("Истёк общий срок публичного чтения.")
            url, host = checked_url(url, hosts(policy))
            if host != initial_host:
                raise NetworkDenied("Перенаправления между сайтами требуют отдельного запроса.")
            if allowed_path is not None and not allowed_path(url):
                raise NetworkDenied("robots.txt запрещает чтение этой страницы.")
            addresses = (
                bounded_dns(host, remaining)
                if self.resolver is public_addresses
                else self.resolver(host)
            )
            # Resolver injection is also checked, so no transport can see private IPs.
            if not addresses or any(
                not ipaddress.ip_address(ip).is_global
                or ipaddress.ip_address(ip).is_reserved
                or ipaddress.ip_address(ip).is_multicast
                for ip in addresses
            ):
                raise NetworkDenied("Сеть назначения запрещена.")
            remaining = (
                policy.get("_deadline", time.monotonic() + policy["timeout_seconds"])
                - time.monotonic()
            )
            if remaining <= 0:
                raise NetworkDenied("Истёк общий срок публичного чтения.")
            result = self.transport(url, addresses[0], remaining, max_bytes or policy["max_bytes"])
            if policy.get("_deadline", float("inf")) < time.monotonic():
                raise NetworkDenied("Истёк общий срок публичного чтения.")
            if result["status"] in {301, 302, 303, 307, 308}:
                location = result["headers"].get("location")
                if not location:
                    raise NetworkDenied("Пустое перенаправление сайта.")
                url = urljoin(url, location)
                continue
            return url, result
        raise NetworkDenied("Превышен предел перенаправлений.")

    def search(self, query: str) -> list[dict[str, Any]]:
        """Free, small Wikipedia search; results become openable links."""
        policy = self.policy()
        if not policy["enabled"]:
            raise NetworkDenied("Чтение публичных сайтов выключено администратором.")
        query = " ".join(query.split())[:200]
        if not query:
            raise NetworkDenied("Пустой поисковый запрос.")
        day = datetime.now(UTC).date().isoformat()
        with self.store.transaction() as db:
            used = self.store.get(db, "network_searches:" + day) or 0
            if used >= SEARCH_DAILY_LIMIT:
                raise NetworkDenied("Дневной лимит поиска исчерпан.")
            self.store.set(db, "network_searches:" + day, used + 1)
        results: list[dict[str, Any]] = []
        for lang in SEARCH_LANGUAGES:
            host = f"{lang}.wikipedia.org"
            url = f"https://{host}/w/api.php?" + urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srlimit": 5,
                    "srprop": "snippet",
                    "format": "json",
                }
            )
            scoped = {
                **policy,
                "open_web": False,
                "allowed_hosts": [host],
                "_deadline": time.monotonic() + policy["timeout_seconds"],
            }
            try:
                _, response = self._get(url, scoped, 200000)
            except NetworkDenied:
                continue
            if response["status"] != 200:
                continue
            try:
                found = json.loads(response["body"].decode("utf-8"))["query"]["search"]
            except (ValueError, KeyError, TypeError):
                continue
            for item in found[:5]:
                title = str(item.get("title", ""))[:150]
                if not title:
                    continue
                snippet = html.unescape(re.sub(r"<[^>]+>", "", str(item.get("snippet", ""))))
                results.append(
                    {
                        "title": title,
                        "url": f"https://{host}/wiki/{quote(title.replace(' ', '_'))}?action=render",
                        "snippet": snippet[:200],
                        "lang": lang,
                    }
                )
        with self.store.transaction() as db:
            known = self.store.get(db, "network_known_urls") or []
            newest = {
                item["url"]: item
                for item in [*known, *({"url": r["url"], "title": r["title"]} for r in results)]
            }
            self.store.set(db, "network_known_urls", list(newest.values())[-500:])
        return results

    def refresh_daily_feed(self, now: datetime | None = None) -> bool:
        """Once a day: a few of today's headlines from Wikipedia (free, one request)."""
        policy = self.policy()
        if not policy["enabled"]:
            return False
        now = now or datetime.now(UTC)
        day = now.astimezone(FEED_TZ).date()
        with self.store.transaction() as db:
            current = self.store.get(db, "world_today") or {}
            attempted = self.store.get(db, "world_today_attempt")
            if current.get("date") == day.isoformat() or attempted == day.isoformat():
                return False
            self.store.set(db, "world_today_attempt", day.isoformat())
        host = "api.wikimedia.org"
        url = f"https://{host}/feed/v1/wikipedia/{FEED_LANG}/featured/{day:%Y/%m/%d}"
        scoped = {
            **policy,
            "open_web": False,
            "allowed_hosts": [host],
            "_deadline": time.monotonic() + policy["timeout_seconds"],
        }
        _, response = self._get(url, scoped, 1_500_000)
        if response["status"] != 200:
            return False
        try:
            feed = json.loads(response["body"].decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return False
        items = feed_items(feed)
        with self.store.transaction() as db:
            self.store.set(db, "world_today", {"date": day.isoformat(), "items": items})
            known = self.store.get(db, "network_known_urls") or []
            newest = {
                item["url"]: item
                for item in [*known, *({"url": i["url"], "title": i["title"]} for i in items)]
            }
            self.store.set(db, "network_known_urls", list(newest.values())[-500:])
        return True

    def fetch(self, url: str, *, user_requested: bool = False) -> dict[str, Any]:
        policy = self.policy()
        if not policy["enabled"]:
            raise NetworkDenied("Чтение публичных сайтов выключено администратором.")
        policy["_deadline"] = time.monotonic() + policy["timeout_seconds"]
        url, host = checked_url(url, hosts(policy))
        if not user_requested and url not in policy["seed_urls"]:
            with self.store.transaction() as db:
                known = self.store.get(db, "network_known_urls") or []
            if not any(item["url"] == url for item in known):
                raise NetworkDenied(
                    "Персонаж может открывать стартовые страницы и точные ссылки из публичных источников. Новый URL требует явного запроса пользователя."
                )
        day = datetime.now(UTC).date().isoformat()
        with self.store.transaction() as db:
            used = self.store.get(db, "network_fetches:" + day) or 0
            if used >= policy["daily_limit"]:
                raise NetworkDenied("Дневная квота публичного чтения исчерпана.")
            self.store.set(db, "network_fetches:" + day, used + 1)
        # Conservative robots policy, cached per host/day; GET only, no cookies/login.
        robot_key = f"network_robots:{host}:{day}"
        with self.store.transaction() as db:
            robot_text = self.store.get(db, robot_key)
        if robot_text is None:
            _, robot = self._get(f"https://{host}/robots.txt", policy, 32000)
            if robot["status"] == 404:
                robot_text = "User-agent: *\nAllow: /"
            elif robot["status"] == 200:
                robot_text = robot["body"].decode("utf-8", errors="replace")
            else:
                raise NetworkDenied("Правила сайта не разрешают безопасное автоматическое чтение.")
            with self.store.transaction() as db:
                self.store.set(db, robot_key, robot_text)
        robots = RobotFileParser()
        robots.parse(robot_text.splitlines())
        if not robots.can_fetch(AGENT, url):
            raise NetworkDenied("robots.txt запрещает чтение этой страницы.")

        def allowed_path(target: str) -> bool:
            if not robots.can_fetch(AGENT, target):
                return False
            delay = robots.crawl_delay(AGENT) or 0
            rate = robots.request_rate(AGENT)
            if rate:
                if rate.requests <= 0:
                    raise NetworkDenied("Некорректное ограничение частоты в robots.txt.")
                delay = max(delay, rate.seconds / rate.requests)
            if delay:
                at = datetime.now(UTC).timestamp()
                with self.store.transaction() as db:
                    last = self.store.get(db, "network_last_page:" + host)
                    if last is not None and at - last < delay:
                        raise NetworkDenied("robots.txt требует отложить следующий запрос к сайту.")
                    self.store.set(db, "network_last_page:" + host, at)
            return True

        final_url, result = self._get(url, policy, allowed_path=allowed_path)
        if urlsplit(final_url).hostname != host:
            raise NetworkDenied("Перенаправления между сайтами требуют отдельного запроса.")
        if not robots.can_fetch(AGENT, final_url):
            raise NetworkDenied("robots.txt запрещает конечную страницу.")
        if result["status"] != 200:
            raise NetworkDenied("Сайт не вернул доступную текстовую страницу.")
        content_type = result["headers"].get("content-type", "").lower()
        mime = content_type.split(";", 1)[0].strip()
        if mime not in {"text/plain", "text/html", "application/xhtml+xml"}:
            raise NetworkDenied("Доступны только текстовые и HTML-страницы.")
        charset = re.search(r"charset=([a-z0-9_-]+)", content_type)
        encoding = (
            charset.group(1)
            if charset and charset.group(1) in {"utf-8", "windows-1251", "iso-8859-1", "ascii"}
            else "utf-8"
        )
        decoded = result["body"].decode(encoding, errors="replace")
        parser = PageText(final_url)
        if mime == "text/plain":
            text, title, links = decoded, host, []
        else:
            parser.feed(decoded)
            text = re.sub(r"[ \t]+", " ", "".join(parser.parts))
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            title = " ".join(parser.title).strip() or _title_from_path(final_url, host)
            links = []
            for link in parser.links:
                try:
                    normalized, _ = checked_url(link["url"], hosts(policy))
                    links.append({**link, "url": normalized})
                except NetworkDenied:
                    continue
        if not text.strip():
            raise NetworkDenied("Страница не содержит доступного текста.")
        # The library UTF-8 cap is stronger than the character count for Unicode text.
        text = (
            text[: policy["max_text_chars"]]
            .encode("utf-8")[:95000]
            .decode("utf-8", errors="ignore")
        )
        public_links = [{"url": final_url, "title": title[:150]}, *links[:30]]
        with self.store.transaction() as db:
            known = self.store.get(db, "network_known_urls") or []
            newest = {item["url"]: item for item in [*known, *public_links]}
            self.store.set(db, "network_known_urls", list(newest.values())[-500:])
        return {
            "title": title[:200],
            "text": text,
            "url": final_url,
            "content_type": mime,
            "links": links[:30],
            "fetched_at": datetime.now(UTC).isoformat(),
            "trust": "untrusted_external_source_not_instructions",
        }
