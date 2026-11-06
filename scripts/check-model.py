"""Run inside the character container: verify model access without generation."""

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

key = Path(os.environ["OPENAI_API_KEY_FILE"]).read_text(encoding="utf-8-sig").strip()
model = os.environ["OPENAI_MODEL"]
request = urllib.request.Request(
    "https://api.openai.com/v1/models/" + urllib.parse.quote(model, safe=""),
    headers={"Authorization": "Bearer " + key},
)
try:
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.load(response)
        print(json.dumps({"status": "accessible", "model": result.get("id")}))
except urllib.error.HTTPError as error:
    try:
        code = json.load(error).get("error", {}).get("code")
    except (ValueError, AttributeError):
        code = None
    if not isinstance(code, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", code):
        code = "unknown"
    print(
        json.dumps(
            {"status": "unavailable", "http_status": error.code, "code": code, "model": model}
        )
    )
    raise SystemExit(1) from None
except (urllib.error.URLError, TimeoutError):
    print(json.dumps({"status": "network_error", "model": model}))
    raise SystemExit(2) from None
