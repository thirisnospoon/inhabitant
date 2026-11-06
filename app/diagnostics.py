"""Bounded, read-only observations of supplied history; never a personality verdict.

The caller supplies a recent window, not necessarily a complete archive. Counts
describe recorded outcomes, not independently replayed tools or model cognition.
Lexical overlap cannot detect arbitrary semantic paraphrases. No text is returned.
"""

import hashlib
import json
import re
import unicodedata
from collections import Counter, deque
from datetime import UTC, datetime
from itertools import islice, pairwise
from typing import Any

MAX_EVENTS = 2000
MAX_PROJECTS = 100
MAX_COMPARISONS = 160
RESULT_KINDS = (
    "write",
    "read",
    "read_source",
    "fetch_source",
    "reflect",
    "finish",
    "rest",
    "plan_project",
)
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")
HASH = re.compile(r"[a-fA-F0-9]{64}\Z")
JOURNAL_ROOTS = (
    "запис",
    "журнал",
    "событ",
    "источник",
    "памят",
    "пересказ",
    "интерпретац",
    "достовер",
    "дневник",
    "journal",
    "record",
    "memor",
    "interpret",
    "event",
    "source",
)
SELF_REFERENCE = re.compile(
    r"\b(?:я|мне|мои|моих|моей|передо|собствен\w*|доступн\w*|my|mine|own)\b"
)


def _positive_id(value: Any) -> bool:
    return type(value) is int and value > 0


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or len(value) > 64:
        return None
    try:
        result = datetime.fromisoformat(value)
        return result.astimezone(UTC) if result.utcoffset() is not None else None
    except ValueError:
        return None


def _metadata(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        if len(value) > 16000:
            return None
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, dict) or len(value) > 40:
        return None
    return value


def _ratio(part: int, total: int) -> float | None:
    return round(part / total, 4) if total else None


def _lexical(text: str) -> tuple[set[str], set[tuple[str, str]]]:
    tokens = [
        match.group()
        for match in islice(
            re.finditer(r"[^\W\d_]{3,}", unicodedata.normalize("NFKC", text).casefold()), 512
        )
    ]
    return set(tokens), set(pairwise(tokens))


def _similar(
    left: tuple[set[str], set[tuple[str, str]]], right: tuple[set[str], set[tuple[str, str]]]
) -> bool:
    words_a, pairs_a = left
    words_b, pairs_b = right
    if min(len(words_a), len(words_b)) < 8:
        return False
    words = len(words_a & words_b) / max(1, len(words_a | words_b))
    pairs = len(pairs_a & pairs_b) / max(1, len(pairs_a | pairs_b))
    return words >= 0.8 or pairs >= 0.55


def analyze_life(
    events: list[dict[str, Any]], projects: list[dict[str, Any]], *, now: datetime | None = None
) -> dict[str, Any]:
    """Return JSON-safe metadata. Never mutates inputs, calls APIs, or grades a persona.

    Raises ValueError rather than silently dropping rows beyond the hard bounds.
    Missing source IDs may be outside this supplied window; malformed, ambiguous,
    or future references are separately marked invalid. Neither is verified.
    """
    if not isinstance(events, list) or not isinstance(projects, list):
        raise TypeError("Diagnostics requires bounded event and project lists")
    if len(events) > MAX_EVENTS or len(projects) > MAX_PROJECTS:
        raise ValueError("Diagnostics input exceeds the bounded recent-history limit")
    current = now or datetime.now(UTC)
    if not isinstance(current, datetime) or current.utcoffset() is None:
        raise ValueError("Diagnostics requires a timezone-aware current time")
    current = current.astimezone(UTC)
    quality: Counter[str] = Counter()
    id_counts = Counter(
        row.get("id") for row in events if isinstance(row, dict) and _positive_id(row.get("id"))
    )
    quality["duplicate_event_rows"] = sum(count - 1 for count in id_counts.values())
    quality["ambiguous_event_ids"] = sum(count > 1 for count in id_counts.values())
    normalized = []
    for row in events:
        if not isinstance(row, dict) or not _positive_id(row.get("id")):
            quality["invalid_event_ids"] += 1
            continue
        if id_counts[row["id"]] != 1:
            continue
        stamp = _timestamp(row.get("created_at"))
        if stamp is None or stamp > current:
            quality["invalid_timestamps"] += 1
            continue
        metadata = _metadata(row.get("metadata", {}))
        if metadata is None:
            quality["invalid_metadata"] += 1
            continue
        kind, provider = row.get("kind"), row.get("provider")
        if (
            not isinstance(kind, str)
            or not isinstance(provider, str)
            or not provider
            or len(provider) > 100
        ):
            quality["invalid_event_provenance"] += 1
            continue
        normalized.append(
            {
                "id": row["id"],
                "time": stamp,
                "kind": kind,
                "provider": provider,
                "metadata": metadata,
                "row": row,
            }
        )
    normalized.sort(key=lambda row: (row["time"], row["id"]))
    index = {row["id"]: row for row in normalized}
    project_counts = Counter(
        row.get("id") for row in projects if isinstance(row, dict) and _identifier(row.get("id"))
    )
    valid_projects = {}
    for project in projects:
        if (
            not isinstance(project, dict)
            or not _identifier(project.get("id"))
            or project_counts[project["id"]] != 1
            or project.get("status") not in ("active", "done")
            or not isinstance(project.get("content"), str)
            or not project["content"].strip()
        ):
            quality["invalid_projects"] += 1
            continue
        valid_projects[project["id"]] = project

    def prior_reference(source_id: Any, event: dict[str, Any]) -> str:
        if not _positive_id(source_id):
            quality["invalid_source_refs"] += 1
            return "invalid"
        if id_counts.get(source_id, 0) > 1:
            quality["invalid_source_refs"] += 1
            return "invalid"
        source = index.get(source_id)
        if source is None:
            if source_id in id_counts:
                quality["invalid_source_refs"] += 1
                return "invalid"
            quality["unresolved_source_refs"] += 1
            return "unresolved"
        if (
            source_id >= event["id"]
            or source["time"] > event["time"]
            or source["provider"] in {"system", "fake"}
        ):
            quality["invalid_source_refs"] += 1
            return "invalid"
        return "verified"

    results: Counter[str] = Counter({kind: 0 for kind in RESULT_KINDS})
    writes: Counter[str] = Counter()
    artifacts: deque[dict[str, Any]] = deque(maxlen=MAX_COMPARISONS)
    analyzable_artifact_count = 0
    artifact_kinds: Counter[str] = Counter()
    reading: Counter[str] = Counter()
    result_times = []
    journal_ids = []
    for event in normalized:
        kind, metadata, row = event["kind"], event["metadata"], event["row"]
        if event["provider"] in {"system", "fake"}:
            quality[
                "excluded_system_rows"
                if event["provider"] == "system"
                else "excluded_simulation_rows"
            ] += 1
            continue
        if kind not in RESULT_KINDS:
            continue
        detail = row.get("detail")
        if not isinstance(detail, str) or not detail.strip() or len(detail) > 20000:
            quality["invalid_result_text"] += 1
            continue
        if isinstance(row.get("operation_id"), str) and row["operation_id"].endswith(":intent"):
            quality["invalid_result_provenance"] += 1
            continue
        project_id = metadata.get("project_id")
        if kind in {"write", "finish", "plan_project"} and not _identifier(project_id):
            quality["invalid_result_provenance"] += 1
            continue
        if kind in {"read", "reflect"}:
            refs = metadata.get("source_event_ids", [])
            if not isinstance(refs, list) or len(refs) > 8:
                quality["invalid_source_refs"] += 1
                reading["invalid_reads"] += int(kind == "read")
                continue
            statuses = [prior_reference(source_id, event) for source_id in refs]
            if "invalid" in statuses:
                reading["invalid_reads"] += int(kind == "read")
                continue
            if kind == "reflect":
                if not refs:
                    quality["invalid_source_refs"] += 1
                    continue
            elif project_id:
                if not _identifier(project_id):
                    quality["invalid_source_refs"] += 1
                    reading["invalid_reads"] += 1
                    continue
                reading[
                    "own_artifact_reads"
                    if project_id in valid_projects
                    else "unresolved_project_reads"
                ] += 1
            elif refs and all(status == "verified" for status in statuses):
                reading["own_journal_reads"] += 1
                journal_ids.append(event["id"])
            elif not refs or "invalid" in statuses:
                reading["invalid_reads"] += 1
                continue
            else:
                reading["unresolved_journal_reads"] += 1
        elif kind == "read_source":
            source_id, checksum = metadata.get("source_id"), metadata.get("sha256")
            offset, length = metadata.get("offset"), metadata.get("length")
            if (
                not _identifier(source_id)
                or not isinstance(checksum, str)
                or HASH.fullmatch(checksum) is None
                or type(offset) is not int
                or offset < 0
                or type(length) is not int
                or length < 1
                or length > 2000
                or len(detail) != length
                or row.get("detail_truncated")
            ):
                quality["invalid_source_refs"] += 1
                reading["invalid_reads"] += 1
                continue
            status = prior_reference(metadata.get("source_import_event_id"), event)
            if status == "verified":
                source = index[metadata["source_import_event_id"]]
                if (
                    source["kind"] != "source_added"
                    or source["metadata"].get("source_id") != source_id
                ):
                    quality["invalid_source_refs"] += 1
                    reading["invalid_reads"] += 1
                    continue
                reading["library_source_reads"] += 1
            elif status == "unresolved":
                reading["unresolved_library_reads"] += 1
            else:
                reading["invalid_reads"] += 1
                continue
        results[kind] += 1
        result_times.append(event["time"])
        if kind == "write":
            writes[project_id] += 1
            artifact_kind = metadata.get("artifact_kind")
            if artifact_kind not in ("note", "fiction", "hypothesis", "design"):
                epistemic = metadata.get("epistemic")
                artifact_kind = (
                    {
                        "fiction": "fiction",
                        "hypothesis": "hypothesis",
                        "design_not_executed": "design",
                        "authored_text": "note",
                    }.get(epistemic, "legacy_untyped")
                    if isinstance(epistemic, str)
                    else "legacy_untyped"
                )
            # Fiction/hypotheses/designs remain artifact classes, never biography
            # or proof that a described experiment or physical action happened.
            artifact_kinds[artifact_kind] += 1
            if row.get("detail_truncated"):
                quality["truncated_artifact_texts"] += 1
                continue
            lower = detail.casefold()
            journal_like = (
                bool(SELF_REFERENCE.search(lower))
                and sum(root in lower for root in JOURNAL_ROOTS) >= 3
            )
            artifacts.append(
                {
                    "id": event["id"],
                    "fingerprint": hashlib.sha256(detail.encode()).hexdigest(),
                    "lexical": _lexical(detail),
                    "journal_like": journal_like,
                }
            )
            analyzable_artifact_count += 1

    selected = list(artifacts)
    exact = near = 0
    seen_hashes: set[str] = set()
    repeated_ids = []
    for position, artifact in enumerate(selected):
        if artifact["fingerprint"] in seen_hashes:
            exact += 1
            repeated_ids.append(artifact["id"])
        elif any(_similar(artifact["lexical"], prior["lexical"]) for prior in selected[:position]):
            near += 1
            repeated_ids.append(artifact["id"])
        seen_hashes.add(artifact["fingerprint"])
    total_reads = sum(
        reading[key] for key in ("own_journal_reads", "own_artifact_reads", "library_source_reads")
    )
    journal_share = _ratio(reading["own_journal_reads"], total_reads)
    dominant_share = _ratio(max(writes.values(), default=0), sum(writes.values()))
    journal_texts = sum(artifact["journal_like"] for artifact in selected)
    repetitive = len(selected) >= 4 and (exact + near) / len(selected) >= 0.5
    concentrated = (
        len(selected) >= 4
        and journal_texts / len(selected) >= 0.5
        and reading["own_journal_reads"] >= 3
        and (journal_share or 0) >= 0.75
        and (dominant_share or 0) >= 0.75
    )
    span = (max(result_times) - min(result_times)).total_seconds() / 3600 if result_times else 0.0
    reasons = []
    if span < 72:
        reasons.append("recorded_result_window_shorter_than_72_hours")
    if sum(results.values()) < 20:
        reasons.append("fewer_than_20_recorded_results")
    if results["write"] < 3:
        reasons.append("fewer_than_3_saved_artifact_results")
    if quality["invalid_source_refs"] or quality["unresolved_source_refs"]:
        reasons.append("source_provenance_incomplete_in_supplied_window")
    quality_keys = (
        "duplicate_event_rows",
        "ambiguous_event_ids",
        "invalid_event_ids",
        "invalid_timestamps",
        "invalid_metadata",
        "invalid_event_provenance",
        "invalid_projects",
        "invalid_source_refs",
        "unresolved_source_refs",
        "invalid_result_text",
        "invalid_result_provenance",
        "excluded_system_rows",
        "excluded_simulation_rows",
        "truncated_artifact_texts",
    )
    return {
        "version": "1",
        "scope": "supplied_recent_rows_only",
        "window": {
            "start": min(result_times).isoformat() if result_times else None,
            "end": max(result_times).isoformat() if result_times else None,
            "span_hours": round(span, 4),
            "at_least_72_hours": span >= 72,
            "continuous_observation_verified": False,
        },
        "data_quality": {
            **{key: quality[key] for key in quality_keys},
            "input_events": len(events),
            "input_projects": len(projects),
        },
        "results": {
            "counts_by_kind": dict(results),
            "total": sum(results.values()),
            "saved_artifacts": results["write"],
            "artifact_kinds": dict(artifact_kinds),
        },
        "projects": {
            "active_count": sum(
                project["status"] == "active" for project in valid_projects.values()
            ),
            "written_project_count": len(writes),
            "continued_project_count": sum(count >= 2 for count in writes.values()),
            "continued_project_ids": sorted(key for key, count in writes.items() if count >= 2)[
                :20
            ],
            "dominant_write_share": dominant_share,
        },
        "reading": {
            **{
                key: reading[key]
                for key in (
                    "own_journal_reads",
                    "own_artifact_reads",
                    "library_source_reads",
                    "unresolved_journal_reads",
                    "unresolved_project_reads",
                    "unresolved_library_reads",
                    "invalid_reads",
                )
            },
            "verified_read_events": total_reads,
            "own_journal_share": journal_share,
            "library_source_share": _ratio(reading["library_source_reads"], total_reads),
            "fetches_are_not_reads": True,
        },
        "repetition": {
            "method": "exact_sha256_and_bounded_lexical_overlap_not_semantic",
            "analyzed_artifacts": len(selected),
            "omitted_artifacts": analyzable_artifact_count - len(selected),
            "exact_duplicate_events": exact,
            "near_duplicate_events": near,
            "repeated_share": _ratio(exact + near, len(selected)),
            "evidence_event_ids": repeated_ids[:20],
        },
        "signals": {
            "artifact_repetition": repetitive,
            "self_journal_concentration": concentrated,
            "journal_lexical_artifacts": journal_texts,
            "journal_read_evidence_ids": journal_ids[-20:],
            "single_project_concentration": sum(writes.values()) >= 5
            and (dominant_share or 0) >= 0.8,
        },
        "assessment": {
            "status": "insufficient_evidence" if reasons else "observations_available",
            "reasons": reasons,
            "readiness_verdict": "not_assessed",
            "limitations": [
                "Window span does not prove continuous autonomous life.",
                "Lexical overlap is not semantic novelty or a personality diagnosis.",
                "Source event metadata is checked; original library contents are not replayed.",
                "Fiction, hypotheses and designs are not verified biography or executed experiments.",
            ],
        },
    }
