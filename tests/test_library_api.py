import json

from fastapi.testclient import TestClient

from app.main import create_app


def test_library_consent_sources_and_export(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "fake")
    app = create_app(tmp_path, schedule=False)
    with TestClient(app) as client:
        private = client.post(
            "/api/library", json={"title": "Private document", "text": "Private original"}
        ).json()
        public = client.post(
            "/api/library",
            json={"title": "Public document", "text": "Public original", "privacy": "public"},
        ).json()
        assert len(client.get("/api/library").json()["results"]) == 2
        assert client.get(f"/api/library/{private['id']}").json()["text"] == "Private original"
        context = json.dumps(app.state.engine.context())
        assert "Private document" not in context
        assert "Public document" not in context  # public visibility is not cloud consent
        consented = client.post(
            "/api/library",
            json={"title": "Shared document", "text": "Shared original", "allow_cloud": True},
        ).json()
        assert "Shared document" in json.dumps(app.state.engine.context())
        exported = [json.loads(line) for line in client.get("/api/export").text.splitlines()]
        sources = [r["data"] for r in exported if r["record_type"] == "library_source"]
        assert {row["id"] for row in sources} == {private["id"], public["id"], consented["id"]}
        assert (
            next(row for row in sources if row["id"] == private["id"])["text"] == "Private original"
        )


def test_disabled_network_and_credential_rejection_leave_no_material(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "fake")
    app = create_app(tmp_path, schedule=False)
    with TestClient(app) as client:
        assert client.get("/api/network").json()["enabled"] is False
        assert (
            client.post("/api/research", json={"url": "https://en.wikipedia.org/"}).status_code
            == 403
        )
        credential = "sk-" + "x" * 35
        for route, payload in (
            ("/api/library", {"title": "Document", "text": credential}),
            ("/api/chat", {"text": credential}),
        ):
            response = client.post(route, json=payload)
            assert response.status_code == 422
            assert credential not in response.text
        assert client.get("/api/library").json()["results"] == []
        assert credential not in client.get("/api/export").text
