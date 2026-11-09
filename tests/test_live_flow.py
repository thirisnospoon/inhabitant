import json
from decimal import Decimal

import httpx
from fastapi.testclient import TestClient

from app.domain import Decision
from app.main import create_app
from app.providers import OpenAIProvider, ProviderConfig


def test_live_api_creates_artifact_and_charges_failed_model_output(tmp_path, monkeypatch):
    for name, value in {
        "MODEL_PROVIDER": "openai",
        "OPENAI_MODEL": "gpt-6-luna",
        "OPENAI_API_KEY": "sk-offline-mock",
        "DAILY_BUDGET_USD": "1",
        "MONTHLY_BUDGET_USD": "5",
        "OPENAI_INPUT_USD_PER_MILLION": ".1",
        "OPENAI_CACHED_INPUT_USD_PER_MILLION": ".01",
        "OPENAI_OUTPUT_USD_PER_MILLION": ".5",
    }.items():
        monkeypatch.setenv(name, value)
    calls = []

    def response(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if len(calls) == 1:
            text = Decision(
                kind="write",
                reason="Проверить идею",
                text="Проверяемый результат",
                project_id="ideas",
                project_title="Свои идеи",
                topic="Форма",
            ).model_dump_json()
        elif len(calls) == 2:
            text = "not valid JSON"
        else:
            text = "Мой проект сохранён в тетради."
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
                "usage": {"input_tokens": 100, "output_tokens": 30},
            },
        )

    provider = OpenAIProvider(
        tmp_path,
        ProviderConfig(
            model="gpt-6-luna",
            input_rate=Decimal(".1"),
            cached_rate=Decimal(".01"),
            output_rate=Decimal(".5"),
            daily_limit=Decimal(1),
            monthly_limit=Decimal(5),
        ),
        "sk-offline-mock",
        client=httpx.Client(transport=httpx.MockTransport(response)),
    )
    monkeypatch.setattr(OpenAIProvider, "from_env", lambda path: provider)
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        assert client.get("/api/state").json()["mode"] == "live"
        assert client.post("/api/step").json()["executed"]
        before = client.get("/api/state").json()
        assert before["projects"][0]["content"] == "Проверяемый результат"
        assert before["usage"]["settled_requests"] == 1
        assert client.post("/api/step").status_code == 503
        after = client.get("/api/state").json()
        assert after["projects"] == before["projects"]
        assert [e for e in after["events"] if e["kind"] != "error"] == before["events"]
        assert after["events"][0]["kind"] == "error"
        assert after["usage"]["settled_requests"] == 2
        assert Decimal(after["usage"]["cost_usd"]) > Decimal(before["usage"]["cost_usd"])
        assert client.post("/api/chat", json={"text": "Что ты создаёшь?"}).status_code == 200
        context = json.loads(calls[2]["input"][1]["content"])["context_continued"]
        assert context["projects"][0]["content"] == "Проверяемый результат"
        assert all(payload["store"] is False for payload in calls)
