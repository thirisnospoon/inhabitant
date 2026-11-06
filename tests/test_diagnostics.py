import copy
import json
from datetime import UTC, datetime, timedelta

import pytest

from app.diagnostics import MAX_COMPARISONS, MAX_EVENTS, MAX_PROJECTS, analyze_life

START = datetime(2026, 1, 1, tzinfo=UTC)
NOW = START + timedelta(days=30)
JOURNAL = (
    "Я снова проверяю собственные записи: журнал событий и память содержат доступные источники. "
    "Пересказ следует отличать от интерпретации, а запись от достоверного наблюдения."
)


def event(identifier, kind="write", *, hour=None, metadata=None, detail=None, **changes):
    return {
        "id": identifier,
        "created_at": (START + timedelta(hours=identifier if hour is None else hour)).isoformat(),
        "kind": kind,
        "provider": "openai",
        "detail": detail if detail is not None else JOURNAL,
        "metadata": {"project_id": "notes", "artifact_kind": "note"}
        if metadata is None
        else metadata,
        **changes,
    }


def project(identifier="notes", **changes):
    return {"id": identifier, "status": "active", "content": "A saved original", **changes}


def analyze(events, projects=None):
    return analyze_life(events, [project()] if projects is None else projects, now=NOW)


def test_journal_loop_is_observable_without_inventing_a_personality_or_rewriting_history():
    events = []
    for number in range(1, 7):
        write_id = number * 2 - 1
        events.append(event(write_id, hour=number * 12))
        events.append(
            event(
                write_id + 1,
                "read",
                hour=number * 12 + 1,
                metadata={"source_event_ids": [write_id]},
            )
        )
    before = copy.deepcopy(events)
    report = analyze(events)
    assert events == before
    assert report["signals"]["self_journal_concentration"]
    assert report["signals"]["artifact_repetition"]
    assert report["repetition"]["exact_duplicate_events"] == 5
    assert report["reading"]["own_journal_share"] == 1.0
    assert report["projects"]["continued_project_count"] == 1
    assert report["assessment"]["readiness_verdict"] == "not_assessed"
    assert JOURNAL not in json.dumps(report, ensure_ascii=False)


def test_new_saved_work_and_read_library_sources_differ_from_fetch_or_self_reading():
    events = [event(1, "source_added", metadata={"source_id": "book-a"}, hour=0)]
    texts = [
        "Ночной трамвай оставил письмо на пустой остановке; адресат вернулся только весной.",
        "Мелодический рисунок строится на нисходящей терции, затем меняет метр и разрешает каденцию.",
        "Пространственная модель использует сетку ячеек: соседство определяется общей гранью куба.",
        "Наблюдаемый спектр содержит четыре линии; измерение ошибки пока требует независимой проверки.",
    ]
    for index, text in enumerate(texts, start=2):
        events.append(
            event(
                index,
                hour=index * 24,
                detail=text,
                metadata={
                    "project_id": "story" if index % 2 else "notes",
                    "artifact_kind": "fiction" if index == 3 else "note",
                },
            )
        )
    events.append(
        event(
            6,
            "read_source",
            hour=130,
            detail="Original source excerpt",
            metadata={
                "source_id": "book-a",
                "source_import_event_id": 1,
                "sha256": "a" * 64,
                "offset": 0,
                "length": 23,
            },
        )
    )
    events.append(event(7, "fetch_source", hour=131, metadata={"source_id": "book-b"}))
    events.append(event(8, "read", hour=132, metadata={"project_id": "story"}))
    report = analyze(events, [project(), project("story")])
    assert not report["signals"]["self_journal_concentration"]
    assert not report["signals"]["artifact_repetition"]
    assert report["projects"]["continued_project_count"] == 2
    assert report["reading"]["library_source_reads"] == 1
    assert report["reading"]["own_artifact_reads"] == 1
    assert report["reading"]["own_journal_reads"] == 0
    assert report["reading"]["library_source_share"] == 0.5
    assert report["results"]["counts_by_kind"]["fetch_source"] == 1
    assert report["results"]["artifact_kinds"]["fiction"] == 1
    assert report["assessment"]["readiness_verdict"] == "not_assessed"


def test_intentions_controls_simulation_imports_and_fetches_do_not_become_creative_success():
    events = [
        event(1, "control", hour=0, provider="system"),
        event(2, "intention", hour=1),
        event(3, "write", hour=2, provider="system"),
        event(4, "write", hour=3, provider="fake"),
        event(5, "source_added", hour=4, metadata={"source_id": "book-a"}),
        event(6, "fetch_source", hour=5, metadata={"source_id": "book-a"}),
        event(7, "write", hour=6, operation_id="operation:intent"),
    ]
    report = analyze(events)
    assert report["results"]["saved_artifacts"] == 0
    assert report["results"]["total"] == 1
    assert report["reading"]["verified_read_events"] == 0
    assert report["data_quality"]["excluded_simulation_rows"] == 1
    assert report["window"]["span_hours"] == 0
    assert report["assessment"]["status"] == "insufficient_evidence"


def test_short_real_window_does_not_pass_even_when_controls_span_a_month():
    events = [event(1, "control", hour=0, provider="system")]
    events += [event(index, hour=100 + index / 60) for index in range(2, 42)]
    report = analyze(events)
    assert not report["window"]["at_least_72_hours"]
    assert report["window"]["span_hours"] < 1
    assert "recorded_result_window_shorter_than_72_hours" in report["assessment"]["reasons"]
    assert report["assessment"]["status"] == "insufficient_evidence"


def test_long_sparse_history_and_long_rich_history_are_never_automatic_readiness():
    sparse = analyze([event(1, hour=0), event(2, hour=96)])
    assert sparse["window"]["at_least_72_hours"]
    assert sparse["assessment"]["status"] == "insufficient_evidence"
    rich = analyze(
        [
            event(index, hour=index * 4, detail=f"Independent artifact number {index}")
            for index in range(1, 25)
        ]
    )
    assert rich["assessment"]["status"] == "observations_available"
    assert rich["assessment"]["readiness_verdict"] == "not_assessed"
    assert not rich["window"]["continuous_observation_verified"]


def test_close_text_variants_are_distinguished_from_exact_repeats():
    texts = [
        JOURNAL,
        JOURNAL.replace("снова", "сегодня"),
        JOURNAL.replace("снова", "теперь"),
        JOURNAL,
    ]
    report = analyze([event(index, detail=text) for index, text in enumerate(texts, start=1)])
    assert report["repetition"]["exact_duplicate_events"] == 1
    assert report["repetition"]["near_duplicate_events"] == 2
    assert report["signals"]["artifact_repetition"]
    assert not report["signals"][
        "self_journal_concentration"
    ]  # No actual journal reading recorded.


def test_unknown_old_sources_are_unresolved_not_fabricated_or_assumed_invalid():
    report = analyze(
        [
            event(20, "read", metadata={"source_event_ids": [1]}),
            event(
                21,
                "read_source",
                detail="Original",
                metadata={
                    "source_id": "book-a",
                    "source_import_event_id": 2,
                    "sha256": "f" * 64,
                    "offset": 0,
                    "length": 8,
                },
            ),
        ]
    )
    assert report["reading"]["own_journal_reads"] == 0
    assert report["reading"]["library_source_reads"] == 0
    assert report["reading"]["unresolved_journal_reads"] == 1
    assert report["reading"]["unresolved_library_reads"] == 1
    assert report["data_quality"]["unresolved_source_refs"] == 2
    assert report["data_quality"]["invalid_source_refs"] == 0


@pytest.mark.parametrize("reference", [True, -1, "1", 2, 3])
def test_bad_or_future_source_ids_never_count_as_verified_reading(reference):
    events = [event(1), event(2, "read", metadata={"source_event_ids": [reference]}), event(3)]
    report = analyze(events)
    assert report["reading"]["own_journal_reads"] == 0
    assert report["reading"]["invalid_reads"] == 1
    assert report["data_quality"]["invalid_source_refs"] == 1


def test_event_id_order_does_not_override_future_timestamps_or_ambiguous_originals():
    events = [event(1, hour=50), event(2, "read", hour=10, metadata={"source_event_ids": [1]})]
    assert analyze(events)["reading"]["invalid_reads"] == 1
    events = [
        event(1),
        event(1, detail="Conflicting original"),
        event(2, "read", metadata={"source_event_ids": [1]}),
    ]
    report = analyze(events)
    assert report["data_quality"]["duplicate_event_rows"] == 1
    assert report["results"]["saved_artifacts"] == 0
    assert report["reading"]["invalid_reads"] == 1


def test_invalid_timestamps_and_non_integer_ids_cannot_manufacture_a_long_experiment():
    events = [
        event(True),
        event("1", hour=1),
        event(2, created_at="2026-01-01T00:00:00"),
        event(3, created_at="not a date"),
        event(4, created_at=(NOW + timedelta(days=1)).isoformat()),
        event(5, hour=1),
    ]
    report = analyze(events)
    assert report["results"]["saved_artifacts"] == 1
    assert report["data_quality"]["invalid_event_ids"] == 2
    assert report["data_quality"]["invalid_timestamps"] == 3
    assert report["window"]["span_hours"] == 0


def test_source_import_link_must_match_the_material_and_actual_excerpt_length():
    import_event = event(1, "source_added", metadata={"source_id": "book-a"})
    read = event(
        2,
        "read_source",
        detail="Original",
        metadata={
            "source_id": "book-b",
            "source_import_event_id": 1,
            "sha256": "a" * 64,
            "offset": 0,
            "length": 8,
        },
    )
    assert analyze([import_event, read])["reading"]["invalid_reads"] == 1
    read["metadata"]["source_id"] = "book-a"
    read["metadata"]["length"] = 9
    assert analyze([import_event, read])["reading"]["invalid_reads"] == 1
    read["metadata"]["length"] = 8
    assert analyze([import_event, read])["reading"]["library_source_reads"] == 1


def test_truncated_artifacts_are_not_misclassified_as_identical_originals():
    report = analyze([event(index, detail_truncated=True) for index in range(1, 10)])
    assert report["results"]["saved_artifacts"] == 9
    assert report["repetition"]["analyzed_artifacts"] == 0
    assert report["repetition"]["exact_duplicate_events"] == 0
    assert report["data_quality"]["truncated_artifact_texts"] == 9


def test_malformed_metadata_is_not_executed_and_does_not_leak_into_output():
    events = [
        event(1, metadata="{broken SECRET}"),
        event(2, metadata=[]),
        event(3, metadata=json.dumps({"project_id": "notes", "artifact_kind": "fiction"})),
        event(
            4, metadata={"project_id": "notes", "artifact_kind": [], "epistemic": {"bad": "type"}}
        ),
    ]
    report = analyze(events)
    assert report["data_quality"]["invalid_metadata"] == 2
    assert report["results"]["artifact_kinds"] == {"fiction": 1, "legacy_untyped": 1}
    assert "SECRET" not in json.dumps(report)


def test_valid_project_continuation_is_counted_across_providers_and_input_order():
    events = [
        event(4, provider="ollama", metadata={"project_id": "other"}),
        event(2, provider="ollama"),
        event(1, provider="openai"),
        event(3, metadata={"project_id": "other"}),
    ]
    projects = [project(), project("other", status="done")]
    report = analyze(events, projects)
    assert report["projects"]["active_count"] == 1
    assert report["projects"]["continued_project_ids"] == ["notes", "other"]
    assert report == analyze(list(reversed(events)), list(reversed(projects)))


def test_output_and_comparison_work_are_bounded_without_returning_prompt_or_original_text():
    events = [
        event(index, detail=f"SECRET private source body {index}")
        for index in range(1, MAX_EVENTS + 1)
    ]
    report = analyze_life(events, [project()], now=START + timedelta(days=100))
    assert report["results"]["saved_artifacts"] == MAX_EVENTS
    assert report["repetition"]["analyzed_artifacts"] == MAX_COMPARISONS
    assert report["repetition"]["omitted_artifacts"] == MAX_EVENTS - MAX_COMPARISONS
    encoded = json.dumps(report)
    assert len(encoded) < 12000
    assert "SECRET" not in encoded
    with pytest.raises(ValueError, match="limit"):
        analyze(events + [event(MAX_EVENTS + 1)])
    with pytest.raises(ValueError, match="limit"):
        analyze([], [project(str(index)) for index in range(MAX_PROJECTS + 1)])


def test_empty_history_has_unknown_ratios_and_no_success_claim():
    report = analyze([], [])
    assert report["reading"]["own_journal_share"] is None
    assert report["repetition"]["repeated_share"] is None
    assert report["window"]["start"] is None
    assert report["assessment"]["status"] == "insufficient_evidence"
