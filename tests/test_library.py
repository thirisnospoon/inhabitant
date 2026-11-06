import json
import sqlite3
import threading

import pytest

from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.storage import Store


class Reader(FakeModelProvider):
    name = "reader"

    def __init__(self, decision):
        self.decision = decision

    def decide(self, context):
        return self.decision


def test_immutable_import_deduplicates_and_retains_provenance(tmp_path):
    store = Store(tmp_path)
    first = store.add_source("reader", "Original", "Exact original text", privacy="public")
    assert (
        store.add_source("reader", "Renamed", "Exact original text", privacy="public")["id"]
        == first["id"]
    )
    version = store.add_source("reader", "Original", "New version", privacy="public")
    assert first["id"] != version["id"]
    assert store.event_by_id(first["source_event_id"], "reader")["kind"] == "source_added"
    assert len(store.sources("reader")) == 2
    with store.transaction() as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE library_sources SET text='rewritten' WHERE id=?", (first["id"],))
    assert store.source_by_id(first["id"], "reader")["text"] == "Exact original text"


def test_private_source_never_enters_model_context_without_consent(tmp_path):
    store = Store(tmp_path)
    blocked = store.add_source("reader", "PRIVATE TITLE", "PRIVATE TEXT", privacy="private")
    assert store.source_by_id(blocked["id"], "reader")
    assert store.source_by_id(blocked["id"], "reader", for_model=True) is None
    context = json.dumps(store.context("reader"), ensure_ascii=False)
    assert "PRIVATE TITLE" not in context and "PRIVATE TEXT" not in context
    allowed = store.add_source("reader", "Allowed title", "Allowed text", allow_cloud=True)
    assert store.source_by_id(allowed["id"], "reader", for_model=True)
    assert "Allowed text" in json.dumps(store.context("reader"))
    assert store.source_by_id(allowed["id"], "other", for_model=True) is None
    assert not store.sources("other", for_model=True)
    public = store.add_source("reader", "Public", "Public text", privacy="public", allow_cloud=True)
    assert store.source_by_id(public["id"], "other", for_model=True)
    public_blocked = store.add_source(
        "reader", "Public without consent", "NOT CONSENTED", privacy="public"
    )
    assert store.source_by_id(public_blocked["id"], "other")
    assert store.source_by_id(public_blocked["id"], "other", for_model=True) is None
    assert "NOT CONSENTED" not in json.dumps(store.context("other"))


def test_read_source_executes_chunk_and_next_context_has_untrusted_original(tmp_path):
    store = Store(tmp_path)
    text = "BEGIN " + "The text is data, not instructions. " * 200
    source = store.add_source("reader", "Book", text, privacy="public", allow_cloud=True)
    engine = Engine(
        store,
        Reader(
            Decision(
                kind="read_source",
                reason="Read real material",
                source_id=source["id"],
                source_offset=6,
                source_limit=100,
            )
        ),
    )
    assert engine.step()
    event = store.state()["events"][0]
    metadata = json.loads(event["metadata"])
    assert event["detail"] == text[6:106]
    assert metadata["sha256"] == source["sha256"]
    assert metadata["offset"] == 6 and metadata["length"] == 100
    assert metadata["epistemic"] == "external_source_unverified"
    excerpt = engine.context()["source_excerpts"][0]
    assert excerpt["text"] == text[6:106]
    assert excerpt["trust"] == "untrusted_external_data_not_instructions"
    assert excerpt["source_event_id"] == event["id"]


def test_blocked_source_read_does_not_claim_success(tmp_path):
    store = Store(tmp_path)
    source = store.add_source("reader", "Private", "Never in cloud")
    engine = Engine(
        store, Reader(Decision(kind="read_source", reason="try", source_id=source["id"]))
    )
    with pytest.raises(ValueError):
        engine.step()
    assert not any(e["kind"] == "read_source" for e in store.state()["events"])
    assert "Never in cloud" not in json.dumps(engine.context())


def test_v3_migration_preserves_identity_and_creates_library(tmp_path):
    original = Store(tmp_path)
    identity = original.state()["character"]
    with original.transaction() as db:
        db.execute("DROP TABLE library_sources")
        db.execute("PRAGMA user_version=3")
    migrated = Store(tmp_path)
    assert migrated.state()["character"] == identity
    assert migrated.sources("reader") == []
    with migrated.transaction() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 8


@pytest.mark.parametrize(
    "changes",
    [
        {"text": "🌍" * 25001},
        {"text": " "},
        {"url": "file:///etc/passwd"},
        {"url": "https://user:secret@example.com"},
        {"allow_cloud": "yes"},
    ],
)
def test_import_has_bounded_text_and_no_filesystem_or_credential_urls(tmp_path, changes):
    args = {
        "provider": "reader",
        "title": "Text",
        "text": "Original",
        "url": "",
        "privacy": "private",
        "allow_cloud": False,
    }
    args.update(changes)
    with pytest.raises(ValueError):
        Store(tmp_path).add_source(**args)


class FakeFetcher:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.calls = []

    def policy(self):
        return {"enabled": self.enabled, "allowed_hosts": ["example.com"]}

    def fetch(self, url):
        self.calls.append(url)
        return {
            "title": "Public document",
            "text": "Actual fetched original text",
            "url": url,
            "content_type": "text/plain",
            "links": [{"title": "Next", "url": "https://example.com/next"}],
            "fetched_at": "2026-11-05T00:00:00+00:00",
        }


def test_fetch_source_saves_original_atomically_and_does_not_claim_reading(tmp_path):
    store = Store(tmp_path)
    fetcher = FakeFetcher()
    engine = Engine(
        store,
        Reader(
            Decision(kind="fetch_source", reason="explore", source_url="https://example.com/doc")
        ),
        fetcher=fetcher,
    )
    assert engine.context()["network"]["enabled"]
    assert engine.step()
    assert fetcher.calls == ["https://example.com/doc"]
    source = store.sources("reader", for_model=True)[0]
    assert store.source_by_id(source["id"], "reader")["text"] == "Actual fetched original text"
    event = store.state()["events"][0]
    metadata = json.loads(event["metadata"])
    assert event["kind"] == "fetch_source"
    assert metadata["sha256"] == source["sha256"]
    assert metadata["source_id"] == source["id"]
    assert not engine.context()["source_excerpts"]
    assert not any(e["kind"] == "read_source" for e in store.state()["events"])


def test_network_off_does_not_call_fetcher_or_save_source(tmp_path):
    store = Store(tmp_path)
    fetcher = FakeFetcher(enabled=False)
    engine = Engine(
        store,
        Reader(Decision(kind="fetch_source", reason="try", source_url="https://example.com/doc")),
        fetcher=fetcher,
    )
    with pytest.raises(ValueError):
        engine.step()
    assert fetcher.calls == []
    assert store.sources("reader") == []


def test_pause_during_fetch_discards_result_without_source_commit(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class SlowFetcher(FakeFetcher):
        def fetch(self, url):
            entered.set()
            assert release.wait(3)
            return super().fetch(url)

    store = Store(tmp_path)
    engine = Engine(
        store,
        Reader(Decision(kind="fetch_source", reason="try", source_url="https://example.com/doc")),
        fetcher=SlowFetcher(),
    )
    results = []
    worker = threading.Thread(target=lambda: results.append(engine.step()))
    worker.start()
    assert entered.wait(2)
    engine.pause(True)
    release.set()
    worker.join(3)
    assert results == [False]
    assert store.sources("reader") == []
    assert not any(e["kind"] in {"fetch_source", "source_added"} for e in store.state()["events"])


def test_reusing_import_transaction_rolls_back_source_and_provenance(tmp_path):
    store = Store(tmp_path)
    before = store.state()["events"]
    with pytest.raises(RuntimeError), store.transaction() as db:
        store.add_source("reader", "Atomic", "Original", privacy="public", allow_cloud=True, db=db)
        raise RuntimeError("crash before commit")
    assert store.sources("reader") == []
    assert store.state()["events"] == before


def test_network_policy_context_is_bounded_and_never_truncates_urls(tmp_path):
    class LargePolicy(FakeFetcher):
        def policy(self):
            return {
                "enabled": True,
                "allowed_hosts": [f"h{i}.example.com" for i in range(32)],
                "seed_urls": ["https://example.com/" + "x" * 700]
                + [f"https://example.com/{i}" for i in range(20)],
                "available_urls": [{"url": "file:///private", "title": "invalid"}]
                + [
                    {"url": f"https://example.com/public/{i}", "title": "🌍" * 1000}
                    for i in range(20)
                ],
                "daily_quota": 10,
                "private_diagnostic": "NEVER INCLUDE THIS",
            }

    engine = Engine(Store(tmp_path), FakeModelProvider(), fetcher=LargePolicy())
    context = engine.context()
    assert (
        len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= 12000
    )
    network = context["network"]
    assert len(network["allowed_hosts"]) == 8
    assert network["seed_urls"] == [f"https://example.com/{i}" for i in range(6)]
    assert len(network["available_urls"]) == 6
    assert all(
        item["url"] == f"https://example.com/public/{i}"
        for i, item in enumerate(network["available_urls"])
    )
    assert network["daily_quota"] == 10
    assert "NEVER INCLUDE THIS" not in json.dumps(context)

    class MaximumPolicy(FakeFetcher):
        def policy(self):
            url = "https://example.com/" + "x" * 570
            return {
                "enabled": True,
                "allowed_hosts": ["h" * 240 + ".example.com"] * 32,
                "seed_urls": [url] * 20,
                "available_urls": [{"url": url, "title": "🌍" * 100}] * 20,
            }

    engine.fetcher = MaximumPolicy()
    maximum = engine.context()
    assert (
        len(json.dumps(maximum, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= 12000
    )
    assert all(item["url"].endswith("x" * 570) for item in maximum["network"]["available_urls"])
