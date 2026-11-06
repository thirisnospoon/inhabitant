from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


def test_openai_without_key_keeps_local_ui_and_controls(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY_FILE", raising=False)
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["model_ready"] is False
        state = client.get("/api/state").json()
        assert state["mode"] == "waiting_configuration"
        assert state["in_flight"] is False
        config = client.get("/api/config").json()
        assert "OPENAI_API_KEY" in config["missing"]
        assert config["external_services"] == ["OpenAI"]
        assert client.post("/api/step").status_code == 503
        assert client.post("/api/control", json={"paused": True}).status_code == 200
        assert client.get("/api/state").json()["paused"]
        assert not client.get("/api/state").json()["projects"]


def test_cross_origin_cannot_start_paid_work(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "fake")
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        assert (
            client.post("/api/step", headers={"Origin": "https://other.example"}).status_code == 403
        )
        assert client.post("/api/step", headers={"Origin": "http://testserver"}).status_code == 200


def test_configuration_does_not_expose_key(tmp_path: Path, monkeypatch):
    secret = "sk-local-test-do-not-expose"
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.delenv("DAILY_BUDGET_USD", raising=False)
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        for route in ("/api/config", "/api/state", "/health"):
            assert secret not in client.get(route).text


@pytest.mark.parametrize("known_quota", [False, True])
def test_restart_with_unresolved_paid_request_requires_manual_resume(
    tmp_path, monkeypatch, known_quota
):
    from decimal import Decimal

    import httpx

    from app.providers import OpenAIProvider, ProviderConfig

    for name, value in {
        "MODEL_PROVIDER": "openai",
        "OPENAI_MODEL": "gpt-6-luna",
        "OPENAI_API_KEY": "sk-mock-only",
        "DAILY_BUDGET_USD": "1",
        "MONTHLY_BUDGET_USD": "5",
        "OPENAI_INPUT_USD_PER_MILLION": ".1",
        "OPENAI_CACHED_INPUT_USD_PER_MILLION": ".01",
        "OPENAI_OUTPUT_USD_PER_MILLION": ".5",
    }.items():
        monkeypatch.setenv(name, value)
    calls = []

    def no_request_expected(request):
        calls.append(request)
        raise AssertionError(
            "An unresolved previous request must block autonomous calls after restart"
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
        "sk-mock-only",
        client=httpx.Client(transport=httpx.MockTransport(no_request_expected)),
    )
    provider.ledger.reserve(Decimal(".001"))
    monkeypatch.setattr(OpenAIProvider, "from_env", lambda path: provider)
    if known_quota:
        from app.storage import Store

        store = Store(tmp_path)
        with store.transaction() as db:
            store.set(
                db,
                "last_error",
                {"code": "provider_quota_exhausted", "message": "Нет кредитов API"},
            )
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        state = client.get("/api/state").json()
        assert state["paused"]
        assert state["last_error"]["code"] == (
            "provider_quota_exhausted" if known_quota else "unresolved_request"
        )
        assert not client.post("/api/step").json()["executed"]
        assert not calls
        held = state["usage"]["reserved_usd"]
        assert client.post("/api/control", json={"paused": False}).status_code == 200
        assert client.get("/api/state").json()["usage"]["reserved_usd"] == held
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        assert not client.get("/api/state").json()["paused"]
        assert client.get("/api/state").json()["usage"]["reserved_usd"] == held
    provider.ledger.reserve(Decimal(".001"))
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        assert client.get("/api/state").json()["paused"]
        assert not client.post("/api/step").json()["executed"]
        assert not calls
