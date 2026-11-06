"""Text-only import validation; importing never opens a path or fetches a URL."""

from hashlib import sha256
from urllib.parse import urlsplit

from app.security import reject_credentials

MAX_SOURCE_BYTES = 100_000


def validate_source(title: str, text: str, url: str, privacy: str, allow_cloud: bool) -> str:
    reject_credentials(title, text, url)
    if not isinstance(title, str) or not title.strip() or len(title) > 300:
        raise ValueError("Source title must contain 1..300 characters")
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text.encode("utf-8")) > MAX_SOURCE_BYTES
    ):
        raise ValueError("Source text must contain 1..100000 UTF-8 bytes")
    if privacy not in {"public", "private"} or type(allow_cloud) is not bool:
        raise ValueError("Invalid source privacy or consent")
    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("Invalid source URL")
    if url:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Source URL must be an HTTP(S) reference without credentials")
    return sha256(text.encode("utf-8")).hexdigest()
