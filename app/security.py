"""Small credential guard; public errors never include the matching secret."""

import re

PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)


class InputRejected(ValueError):
    pass


def reject_credentials(*values: str) -> None:
    if any(pattern.search(value) for value in values for pattern in PATTERNS):
        raise InputRejected(
            "Обнаружены возможные учётные данные. Удалите ключи и секреты из материала."
        )
