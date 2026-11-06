import httpx
from fastapi.testclient import TestClient

from app.domain import Decision
from app.main import create_app
from app.ollama import OllamaAdapter
from app.settings import Settings


def test_unconfigured_ollama_never_requires_or_reads_openai_key(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(tmp_path / "must-not-be-read"))
    for name in (
        "OLLAMA_MODEL",
        "OLLAMA_BASE_URL",
        "OLLAMA_LOCAL_ONLY_CONFIRMED",
        "OLLAMA_STRUCTURED_OUTPUTS_VERIFIED",
    ):
        monkeypatch.delenv(name, raising=False)
    assert "OPENAI_API_KEY" not in Settings.from_env(tmp_path).missing()
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        config = client.get("/api/config").json()
        assert config["provider"] == "ollama"
        assert config["external_services"] == []
        assert set(config["missing"]) == {
            "OLLAMA_MODEL",
            "OLLAMA_BASE_URL",
            "OLLAMA_LOCAL_ONLY_CONFIRMED",
            "OLLAMA_STRUCTURED_OUTPUTS_VERIFIED",
        }
        assert client.post("/api/step").status_code == 503
        assert client.get("/api/state").json()["mode"] == "waiting_configuration"


def test_configured_ollama_uses_router_and_same_resident_world(tmp_path, monkeypatch):
    from app.storage import Store

    for name, value in {
        "MODEL_PROVIDER": "ollama",
        "OLLAMA_MODEL": "local-test",
        "OLLAMA_BASE_URL": "http://ollama:11434",
        "OLLAMA_LOCAL_ONLY_CONFIRMED": "1",
        "OLLAMA_STRUCTURED_OUTPUTS_VERIFIED": "1",
    }.items():
        monkeypatch.setenv(name, value)
    old = Store(tmp_path, world_id="resident", legacy_provider="openai")
    identity = old.state("openai")["character"]["id"]
    source = old.add_source("openai", "Prior source", "Original source", allow_cloud=True)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "model": "local-test",
                "done": True,
                "done_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": Decision(
                        kind="rest", reason="A real local response would choose rest"
                    ).model_dump_json(),
                },
                "prompt_eval_count": 100,
                "eval_count": 20,
            },
        )

    monkeypatch.setattr(
        "app.ollama.OllamaAdapter",
        lambda config: OllamaAdapter(
            config, client=httpx.Client(transport=httpx.MockTransport(respond))
        ),
    )
    with TestClient(create_app(tmp_path, schedule=False)) as client:
        assert client.get("/api/state").json()["character"]["id"] == identity
        assert client.get(f"/api/library/{source['id']}").json()["provider"] == "openai"
        assert client.post("/api/step").json()["executed"] is True
        state = client.get("/api/state").json()
        assert state["provider"] == "ollama" and state["model_queue"]["pending"] == 0
        assert state["events"][0]["provider"] == "ollama"
        assert len(requests) == 1
        assert str(requests[0].url) == "http://ollama:11434/api/chat"
