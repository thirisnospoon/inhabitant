"""Deterministic simulation signals derived from recorded operations, not personality."""

from copy import deepcopy
from datetime import UTC, datetime
from typing import NotRequired, Protocol, TypedDict


class RecoveryNotice(TypedDict):
    elapsed_rest_seconds: float
    basis: str
    provisional: bool


class LifeChange(TypedDict):
    source_operation_id: str
    source_event_id: NotRequired[int]
    kind: str
    at: str
    deltas: dict[str, float]


class LifeState(TypedDict):
    simulation: bool
    provider: str
    signals: dict[str, float]
    changes: list[LifeChange]
    source_operation_id: str | None
    source_event_id: NotRequired[int]
    source_kind: str
    rest_started_at: str | None
    rest_duration_seconds: int
    updated_at: NotRequired[str]
    recovery_notice: NotRequired[RecoveryNotice]


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


def initial_state(provider: str) -> LifeState:
    return {
        "simulation": True,
        "provider": provider,
        "signals": {
            "energy": 0.7,
            "focus": 0.5,
            "curiosity": 0.5,
            "frustration": 0.0,
            "satisfaction": 0.0,
            "social_drive": 0.5,
            "stimulation": 0.3,
            "valence": 0.0,
        },
        "changes": [],
        "source_operation_id": None,
        "source_kind": "initial",
        "rest_started_at": None,
        "rest_duration_seconds": 0,
    }


def recovered(state: LifeState | None, provider: str, timestamp: datetime) -> LifeState:
    result = (
        deepcopy(state) if state and state.get("provider") == provider else initial_state(provider)
    )
    started = result.get("rest_started_at")
    if started:
        elapsed = max(0.0, (timestamp - datetime.fromisoformat(started)).total_seconds())
        elapsed = min(elapsed, result.get("rest_duration_seconds", 0))
        result["signals"]["energy"] = min(1.0, result["signals"]["energy"] + elapsed / 3600 * 0.2)
        result["signals"]["stimulation"] = max(
            0.0, result["signals"]["stimulation"] - elapsed / 3600 * 0.15
        )
        result["recovery_notice"] = {
            "elapsed_rest_seconds": elapsed,
            "basis": "elapsed time since recorded rest; no offline actions inferred",
            "provisional": True,
        }
    return result


# Only bodily pacing is formulaic. Curiosity, satisfaction and valence follow the
# character's own appraisals (app.selfhood.record_appraisal), not fixed rewards.
DELTAS: dict[str, dict[str, float]] = {
    "write": {"energy": -0.03, "focus": 0.04, "stimulation": 0.03},
    "read": {"energy": -0.01, "stimulation": 0.02},
    "reflect": {"energy": -0.02, "focus": 0.02, "stimulation": -0.01},
    "finish": {"focus": -0.02},
    "chat": {"social_drive": -0.03, "stimulation": 0.02},
    "failure": {"frustration": 0.08},
    "rest": {"focus": -0.03},
    "sleep": {},
}


def transition(
    state: LifeState | None,
    provider: str,
    kind: str,
    operation_id: str,
    timestamp: datetime,
    rest_seconds: int = 0,
) -> LifeState:
    result = recovered(state, provider, timestamp)
    if "recovery_notice" in result:
        result["recovery_notice"]["provisional"] = False
    deltas = DELTAS[kind]
    for key, delta in deltas.items():
        lower = -1.0 if key == "valence" else 0.0
        result["signals"][key] = round(max(lower, min(1.0, result["signals"][key] + delta)), 6)
    if kind == "sleep":
        signals = result["signals"]
        signals["energy"] = max(signals["energy"], 0.95)
        signals["stimulation"] = min(signals["stimulation"], 0.1)
        signals["focus"] = 0.5
        signals["frustration"] = round(signals["frustration"] * 0.3, 6)
    result.update(
        {
            "source_operation_id": operation_id,
            "source_kind": kind,
            "updated_at": timestamp.isoformat(),
            "rest_started_at": timestamp.isoformat() if kind == "rest" else None,
            "rest_duration_seconds": rest_seconds if kind == "rest" else 0,
        }
    )
    result["changes"] = (
        result["changes"]
        + [
            {
                "source_operation_id": operation_id,
                "kind": kind,
                "at": timestamp.isoformat(),
                "deltas": deltas,
            }
        ]
    )[-12:]
    return result
