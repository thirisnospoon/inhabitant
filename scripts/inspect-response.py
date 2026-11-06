"""Explicit one-request provider diagnosis; emits only redacted error information."""

import json
import os
import re
from pathlib import Path

from app.engine import Engine
from app.providers import OpenAIProvider, ProviderError
from app.storage import Store

provider = OpenAIProvider.from_env(Path(os.environ["DATA_DIR"]))


def inspect(response):
    response.read()
    if response.status_code == 200:
        print(json.dumps({"http_status": 200}))
        return
    try:
        error = response.json().get("error", {})
    except (ValueError, AttributeError):
        error = {}
    safe = {"http_status": response.status_code}
    for name in ("type", "code", "param", "message"):
        value = str(error.get(name, ""))
        value = value.replace(provider._key, "[redacted]")
        value = re.sub(r"sk-[A-Za-z0-9_-]+", "[redacted]", value)
        value = re.sub(r"[A-Za-z0-9_-]{28,}", "[long-token]", value)
        safe[name] = value[:600]
    print(json.dumps(safe, ensure_ascii=False))


provider._client.event_hooks["response"] = [inspect]
try:
    result = provider.decide(Engine(Store(Path(os.environ["DATA_DIR"])), provider).context())
    print(json.dumps({"decision_valid": True, "kind": result.kind}))
except ProviderError:
    print(json.dumps({"decision_valid": False}))
finally:
    provider.close()
