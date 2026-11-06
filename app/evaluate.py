"""Accelerated infrastructure soak. This never evaluates real model personality."""

import argparse
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from app.backup import copy_database
from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.storage import Store


class ManualClock:
    def __init__(self, timestamp: datetime):
        self.timestamp = timestamp

    def now(self) -> datetime:
        return self.timestamp

    def advance(self, seconds: int) -> None:
        self.timestamp += timedelta(seconds=seconds)


def run(output: Path, ticks: int = 2160) -> dict:
    if output.exists():
        raise ValueError("Use a new output directory; existing histories are never overwritten")
    output.mkdir(parents=True)
    clock = ManualClock(datetime(2026, 11, 2, tzinfo=UTC))
    store = Store(output / "world")
    engine = Engine(store, FakeModelProvider(), clock=clock)
    identity = store.state()["character"]
    executed = rest_skips = restarts = 0
    first_write_id = None
    for tick in range(ticks):
        if tick and tick % 97 == 0:
            engine = Engine(Store(output / "world"), FakeModelProvider(), clock=clock)
            assert engine.store.state()["character"] == identity
            restarts += 1
        if tick and tick % 131 == 0:
            engine.pause(True)
            before = engine.store.state()["events"]
            assert not engine.step()
            assert engine.store.state()["events"] == before
            engine.pause(False)
        if engine.step():
            executed += 1
            for event in engine.store.history("fake", limit=4):
                if first_write_id is None and event["kind"] == "write":
                    first_write_id = event["id"]
            wake = engine.store.state().get("wake_at")
            if wake and datetime.fromisoformat(wake) > clock.now():
                assert not engine.step(), "Rest must not purchase or execute another action"
                rest_skips += 1
        if tick % 30 == 0:
            engine.store.consolidate("fake", "day")
            engine.store.consolidate("fake", "week")
        clock.advance(120)
    store = engine.store
    store.consolidate("fake", "day")
    store.consolidate("fake", "week")
    events = []
    before = None
    while True:
        batch = store.history("fake", before_id=before, limit=100)
        events.extend(batch)
        if len(batch) < 100:
            break
        before = batch[-1]["id"]
    event_ids = {event["id"] for event in events}
    digests = store.summaries("fake", limit=100)
    for digest in digests:
        assert set(digest["source_event_ids"]).issubset(event_ids)
    counts = Counter(event["kind"] for event in events)
    assert executed > 0 and counts["write"] > 0 and counts["read"] > 0
    assert first_write_id is not None and store.event_by_id(first_write_id, "fake")

    class OriginalReader(FakeModelProvider):
        def decide(self, context: dict) -> Decision:
            return Decision(
                kind="read",
                reason="Техническая проверка старого оригинала",
                source_event_ids=[first_write_id],
            )

    reader = Engine(store, OriginalReader(), clock=clock)
    assert reader.step(), "The original from early history must remain readable by ID"
    original_probe = store.state()["events"][0]
    assert first_write_id in json.loads(original_probe["metadata"])["source_event_ids"]
    copy_database(store.path, output / "backup.sqlite3")
    copy_database(output / "backup.sqlite3", output / "restored" / "life.sqlite3")
    restored = Store(output / "restored")
    assert restored.state()["character"] == identity
    assert restored.state()["events"] == store.state()["events"]
    context = reader.context()
    context_bytes = len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode())
    assert context_bytes <= 12000
    report = {
        "kind": "accelerated_infrastructure_soak",
        "real_model": False,
        "warning": "Simulated clock and deterministic fake provider; not 72 real hours or evidence of independent personality.",
        "ticks": ticks,
        "simulated_hours": ticks / 30,
        "paid_calls": 0,
        "executed_steps": executed,
        "restarts": restarts,
        "rest_checks": rest_skips,
        "event_counts": dict(counts),
        "digest_versions_checked": len(digests),
        "original_event_opened": first_write_id,
        "bounded_context_bytes": context_bytes,
        "backup_restore": "verified",
        "identity": identity["id"],
        "database": str(store.path.resolve()),
        "status": "passed",
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=2160)
    parser.add_argument("--output", type=Path, default=Path("output/evaluation") / uuid4().hex[:10])
    args = parser.parse_args()
    if args.ticks < 4 or args.ticks > 100000:
        parser.error("ticks must be within 4..100000")
    print(json.dumps(run(args.output, args.ticks), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
