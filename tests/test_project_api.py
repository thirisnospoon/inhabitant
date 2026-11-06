import json

from fastapi.testclient import TestClient

from app.domain import Decision, FakeModelProvider
from app.main import create_app
from app.projects import ProjectPlan


class Scripted(FakeModelProvider):
    name = "openai"

    def __init__(self, decision):
        self.decision = decision

    def decide(self, context):
        return self.decision


def test_project_passport_versions_originals_and_export(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "fake")
    monkeypatch.setenv("CHARACTER_WORLD_ID", "resident")
    app = create_app(tmp_path, schedule=False)
    engine = app.state.engine
    engine.provider = Scripted(
        Decision(kind="write", reason="Create", project_id="own", text="Original")
    )
    assert engine.step()
    engine.provider = Scripted(
        Decision(
            kind="plan_project",
            reason="Plan",
            project_id="own",
            plan=ProjectPlan(goal="Develop the original", next_step="Examine a new argument"),
        )
    )
    assert engine.step()
    with TestClient(app) as client:
        project = client.get("/api/projects/own").json()
        assert project["content"] == "Original"
        assert project["passport"]["next_step"] == "Examine a new argument"
        versions = client.get("/api/projects/own/versions").json()["results"]
        assert len(versions) == 2 and all("content" not in row for row in versions)
        assert client.get("/api/projects/own/versions/1").json()["content"] == "Original"
        assert client.get("/api/projects/own/versions/1").json()["plan"] is None
        assert client.get("/api/projects/own/versions/99").status_code == 404
        assert client.get("/api/projects/absent/versions").status_code == 404
        exported = [json.loads(row) for row in client.get("/api/export").text.splitlines()]
        snapshots = [row["data"] for row in exported if row["record_type"] == "project_version"]
        assert len(snapshots) == 2
        assert all(
            row["content"] == "Original" and row["provider"] == "openai" for row in snapshots
        )
