"""The selected person's expected pulse, for the live simulator.

"Default" (no person) uses none of this: the detector then behaves exactly as without it.
A person S1..S15 is one anonymised PPG-DaLiA subject. Their model was trained by
data_processing/personal_pulse.py; it predicts the pulse expected from the wrist's movement now
and over the last minutes. A personal model is used only where it beat the general model (trained
on the other subjects) on held-out time blocks; otherwise that person uses the general model.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from data_processing.personal_pulse import METRICS_PATH, MODEL_PATH, ActivityHistory

DEFAULT = "default"
_LOADED: dict[Path, dict[str, dict[str, Any]]] = {}


def _load(path: Path) -> dict[str, dict[str, Any]]:
    """Our own file, made by personal_pulse.py (never load one from elsewhere: joblib can run
    code). Loaded once per process; the models are only read, never changed."""
    if path not in _LOADED:
        import joblib

        _LOADED[path] = joblib.load(path)["people"]
    return _LOADED[path]


@dataclass(frozen=True)
class PersonalLimits:
    """From held-out errors while not moving (personal_pulse.thresholds)."""

    close_bpm: float  # |actual - expected| up to this: "close to expected"
    gap_bpm: float  # actual - expected at least this, inside the limits: "large unexplained gap"


class PersonalPulse:
    def __init__(self, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH) -> None:
        self._people: dict[str, dict[str, Any]] = {}
        self._metrics: dict[str, Any] = {}
        if model_path.exists():
            self._people = _load(model_path)
        if metrics_path.exists():
            self._metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.history = ActivityHistory()
        self.selected: str | None = None
        self.expected_bpm: float | None = None
        self._resting: dict[str, float] = {}

    @property
    def names(self) -> list[str]:
        return sorted(self._people, key=lambda name: int(name[1:]))

    def select(self, person: str | None) -> None:
        if person in (None, "", DEFAULT):
            self.selected, self.expected_bpm = None, None
            return
        if not isinstance(person, str) or not re.fullmatch(r"S\d{1,2}", person) or person not in self._people:
            raise ValueError("choose Default or one of the listed people")
        self.selected, self.expected_bpm = person, None

    def reset(self) -> None:
        self.history.reset()
        self.expected_bpm = None

    def update(self, movement_g: float) -> float | None:
        """One window. The movement history is always kept (it is the wearer's, whoever is
        selected); the expected pulse only when a person is selected."""
        inputs = self.history.update(movement_g)
        if self.selected is None:
            self.expected_bpm = None
            return None
        expected = self._predict(self.selected, inputs)
        self.expected_bpm = expected if math.isfinite(expected) else None
        return self.expected_bpm

    def _predict(self, person: str, inputs: np.ndarray) -> float:
        entry = self._people[person]
        row = inputs.reshape(1, -1)
        expected = float(entry["general"].predict(row)[0])
        if entry["kind"] == "personal":
            expected = float(entry["personal"].predict(np.column_stack([row, [[expected]]]))[0])
        return expected

    def resting_expected(self, person: str) -> float:
        """The pulse expected after a while sitting still (for the simulator's rest scenario)."""
        if person not in self._resting:
            history = ActivityHistory()
            for _ in range(60):
                inputs = history.update(0.0)
            self._resting[person] = round(self._predict(person, inputs), 1)
        return self._resting[person]

    def limits(self) -> PersonalLimits | None:
        if self.selected is None:
            return None
        entry = self._people[self.selected]
        return PersonalLimits(float(entry["close_bpm"]), float(entry["gap_bpm"]))

    def summary(self, actual_bpm: float | None) -> dict[str, Any]:
        """For the page: no subject details, only the dataset number, model kind and errors."""
        per_subject = self._metrics.get("per_subject", {})
        options = [
            {"id": name, "uses": self._people[name]["kind"],
             "held_out_mae_bpm": per_subject.get(name, {}).get("held_out_mae_bpm")}
            for name in self.names
        ]
        selected = None
        if self.selected is not None:
            limits = self.limits()
            gap = (
                actual_bpm - self.expected_bpm
                if actual_bpm is not None and self.expected_bpm is not None and math.isfinite(actual_bpm)
                else None
            )
            selected = {
                "id": self.selected,
                "uses": self._people[self.selected]["kind"],
                "expected_bpm": round(self.expected_bpm, 1) if self.expected_bpm is not None else None,
                "resting_expected_bpm": self.resting_expected(self.selected),
                "actual_bpm": round(actual_bpm, 1) if actual_bpm is not None and math.isfinite(actual_bpm) else None,
                "gap_bpm": round(gap, 1) if gap is not None else None,
                "close_bpm": limits.close_bpm,
                "gap_limit_bpm": limits.gap_bpm,
                "held_out_mae_bpm": per_subject.get(self.selected, {}).get("held_out_mae_bpm"),
            }
        return {"available": bool(self._people), "options": options, "selected": selected}
