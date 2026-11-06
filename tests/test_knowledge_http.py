import json

from fastapi.testclient import TestClient

from app.knowledge import KnowledgeInput, KnowledgeStore
from app.main import create_app


def test_private_knowledge_is_visible_to_owner_and_exported_with_correction_history(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MODEL_PROVIDER", "fake")
    app = create_app(tmp_path, schedule=False)
    store = app.state.engine.store
    source = store.add_source("fake", "Private source", "Original material", allow_cloud=False)
    knowledge = KnowledgeStore(store, "fake")
    value = KnowledgeInput(
        title="Claim 100%",
        body="An initial assertion",
        source_refs=[{"kind": "source", "id": source["id"]}],
    )
    first = knowledge.create(value)
    second = knowledge.update(
        first["knowledge_id"],
        value.model_copy(update={"body": "An explicitly corrected assertion"}),
        expected_version=1,
        correction_reason="The original interpretation was too broad",
    )
    with TestClient(app) as client:
        rows = client.get("/api/knowledge", params={"q": "100%"}).json()["results"]
        assert len(rows) == 1 and rows[0]["verified"] is False
        assert rows[0]["allow_cloud"] is False
        assert client.get("/api/knowledge", params={"q": "%anything"}).json()["results"] == []
        identifier = first["knowledge_id"]
        assert client.get(f"/api/knowledge/{identifier}").json()["version"] == 2
        assert (
            client.get(f"/api/knowledge/{identifier}", params={"version": 1}).json()["body"]
            == "An initial assertion"
        )
        assert len(client.get(f"/api/knowledge/{identifier}/versions").json()["results"]) == 2
        assert client.get("/api/knowledge/missing").status_code == 404
        assert knowledge.get(identifier, for_model=True) is None
        exported = [json.loads(line) for line in client.get("/api/export").text.splitlines()]
        versions = [row["data"] for row in exported if row["record_type"] == "knowledge_version"]
        assert [row["version"] for row in versions] == [1, 2]
        assert second["corrects_version"] == 1
