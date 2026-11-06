"""Small local-to-server smoke driver; no API keys are accepted or printed."""

import argparse
import json
import urllib.error
import urllib.request


def request(path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        "http://127.0.0.1:18880" + path, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=100) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        return {"http_status": error.code, "error": "Application request did not complete"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pause", "resume", "step", "chat", "status"])
    args = parser.parse_args()
    if args.action in {"pause", "resume"}:
        print(json.dumps(request("/api/control", {"paused": args.action == "pause"})))
    elif args.action == "step":
        print(json.dumps(request("/api/step", {}), ensure_ascii=False))
    elif args.action == "chat":
        print(
            json.dumps(
                request(
                    "/api/chat",
                    {
                        "text": "Коротко: что ты уже реально сделал и что намерен продолжить? Не выполняй ничего специально ради проверки."
                    },
                ),
                ensure_ascii=False,
            )
        )
    state = request("/api/state")
    print(
        json.dumps(
            {
                key: state.get(key)
                for key in (
                    "provider",
                    "model",
                    "mode",
                    "paused",
                    "current_activity",
                    "last_error",
                    "usage",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                "projects": [
                    {
                        "id": p["id"],
                        "title": p["title"],
                        "status": p["status"],
                    "preview": p["content"][-1200:],
                    }
                    for p in state.get("projects", [])
                ],
                "recent_events": [
                    {key: event.get(key) for key in ("id", "kind", "title", "created_at")}
                    for event in state.get("events", [])[:4]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
