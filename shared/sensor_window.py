"""The message the watch sends to the backend: one 8-second window of readings."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from datetime import datetime

WINDOW_SECONDS = 8
PPG_HZ = 64  # PPG-DaLiA wrist PPG sampling rate
ACC_HZ = 32  # PPG-DaLiA wrist accelerometer sampling rate
PPG_SAMPLES = WINDOW_SECONDS * PPG_HZ  # 512
ACC_SAMPLES = WINDOW_SECONDS * ACC_HZ  # 256

# There is deliberately no "live" source: we do not have a physical watch.
SOURCES = ("replay", "synthetic")


@dataclass(frozen=True)
class SensorWindow:
    """One window of readings. Raises ValueError if anything is invalid."""

    source: str  # "replay" (recorded dataset) or "synthetic" (generated)
    timestamp: str  # start of the window, ISO 8601 with time zone
    ppg: list[float]
    acc_x: list[float]  # unit: g
    acc_y: list[float]  # unit: g
    acc_z: list[float]  # unit: g

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        _check_timestamp(self.timestamp)
        _check_channel("ppg", self.ppg, PPG_SAMPLES)
        for name in ("acc_x", "acc_y", "acc_z"):
            _check_channel(name, getattr(self, name), ACC_SAMPLES)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> SensorWindow:
        try:
            data = json.loads(text)
        except (TypeError, ValueError, RecursionError) as error:
            raise ValueError("message is not valid JSON") from error
        expected = {field.name for field in fields(cls)}
        if not isinstance(data, dict) or set(data) != expected:
            raise ValueError(f"message must have exactly these keys: {sorted(expected)}")
        return cls(**data)


def _check_timestamp(value: object) -> None:
    if not isinstance(value, str):
        raise ValueError("timestamp must be text")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError("timestamp must be ISO 8601") from error
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a time zone")


def _check_channel(name: str, values: object, length: int) -> None:
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"{name} must be a list of {length} numbers")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} contains a value that is not a number")
        # Rejects NaN, infinity and absurdly large values.
        if not -1_000_000 <= value <= 1_000_000:
            raise ValueError(f"{name} contains an out-of-range value")
