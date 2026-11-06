import json

from fastapi.testclient import TestClient

from app.domain import Decision, FakeModelProvider
from app.main import create_app


def test_knowledge_sources_history_full_artifact_and_export(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "fake")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-part-of-export")
    app = create_app(tmp_path, schedule=False)
    with TestClient(app) as client:
        assert client.post("/api/step").json()["executed"]
        state = client.get("/api/state").json()
        sources = client.get("/api/summaries").json()["results"]
        assert {entry["period"] for entry in sources} == {"day", "week"}
        for source_id in sources[0]["source_event_ids"]:
            original = client.get(f"/api/events/{source_id}").json()
            assert original["id"] == source_id
        first = client.get("/api/history?limit=2").json()
        second = client.get(f"/api/history?limit=2&before_id={first['next_before_id']}").json()
        ids = [item["id"] for item in first["results"] + second["results"]]
        assert len(ids) == len(set(ids)) == len(state["events"])
        assert client.get("/api/history?limit=101").status_code == 422
        assert client.get("/api/events/999999").status_code == 404
        assert client.get("/api/projects/missing").status_code == 404
        content = "Полный текст артефакта. " * 1500
        project_id = state["projects"][0]["id"]
        with app.state.engine.store.transaction() as db:
            db.execute("UPDATE projects SET content=? WHERE id=?", (content, project_id))
        preview = client.get("/api/state").json()["projects"][0]
        assert preview["content_truncated"]
        assert len(preview["content"]) <= 6000
        assert client.get(f"/api/projects/{project_id}").json()["content"] == content
        result = client.get("/api/export")
        assert result.status_code == 200
        assert "attachment" in result.headers["content-disposition"]
        assert "sk-not-part-of-export" not in result.text
        exported = [json.loads(line) for line in result.text.splitlines()]
        assert any(
            row["record_type"] == "project" and row["data"]["content"] == content
            for row in exported
        )
        assert any(row["record_type"] == "summary" for row in exported)
        assert client.post("/api/consolidate").status_code == 200


def test_source_routes_respect_origin_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "fake")
    app = create_app(tmp_path, schedule=False)
    with app.state.engine.store.transaction() as db:
        app.state.engine.store.event(db, "write", "Other run", "Other history", provider="other")
        foreign = db.execute("SELECT max(id) FROM events").fetchone()[0]
    with TestClient(app) as client:
        assert client.get(f"/api/events/{foreign}").status_code == 404
        assert foreign not in {row["id"] for row in client.get("/api/history").json()["results"]}
        assert not client.get("/api/memory?q=Other").json()["results"]
        assert "Other history" not in client.get("/api/export").text


def test_fiction_remains_fiction_through_artifact_retrieval_and_digest(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "fake")

    class FictionProvider(FakeModelProvider):
        def decide(self, context):
            return Decision(
                kind="write",
                reason="Создать вымысел",
                project_id="story",
                project_title="Придуманная история",
                artifact_kind="fiction",
                text="Художественный текст: в городе жили летающие дома.",
            )

    app = create_app(tmp_path, schedule=False)
    app.state.engine.provider = FictionProvider()
    with TestClient(app) as client:
        assert client.post("/api/step").json()["executed"]
        artifact = client.get("/api/projects/story").json()
        assert artifact["artifact_kind"] == "fiction"
        original = client.get(f"/api/events/{artifact['source_event_ids'][0]}").json()
        assert json.loads(original["metadata"])["epistemic"] == "fiction"
        digest = client.get("/api/summaries").json()["results"][0]
        assert digest["artifact_kinds"] == {"fiction": 1}
        excerpt = next(item for item in digest["observed_activity"] if item["kind"] == "write")
        assert excerpt["epistemic"] == "fiction"
        assert "[вымысел]" in digest["detail"]
