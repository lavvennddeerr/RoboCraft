"""Automatic baseline learning and convergence for resting heart-rate profiles."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, List, Optional

from ai_agent.detector import EmergencyDetector
from ai_agent.models import PatientProfile

# Automatic calibration never learns a resting rate outside this range, so a wearer who is
# already in trouble while calibrating cannot teach the watch that the trouble is "normal".
# A wearer whose true resting range is outside it needs PATIENT_REST_* set by a person instead.
CALIBRATION_MIN_BPM = 40.0
CALIBRATION_MAX_BPM = 120.0


@dataclass
class AutoBaselineLearner:
    """Feeds HR samples automatically, tracks mean convergence, and builds PatientProfile.

    Readings outside floor_min_bpm..ceiling_max_bpm (40-120) are refused, and the learned range is
    kept inside it too."""

    min_samples: int = 6
    max_samples: int = 20
    stable_steps_required: int = 3
    max_mean_delta_bpm: float = 1.5
    max_std_bpm: float = 8.0
    min_half_width_bpm: float = 12.0
    std_multiplier: float = 2.0
    floor_min_bpm: float = CALIBRATION_MIN_BPM
    ceiling_max_bpm: float = CALIBRATION_MAX_BPM
    persist_seconds: Optional[float] = None
    samples: List[float] = field(default_factory=list)
    _means: List[float] = field(default_factory=list)
    _stable_streak: int = 0
    _converged: bool = False

    def __post_init__(self) -> None:
        if self.min_samples < 2:
            raise ValueError("min_samples must be at least 2")
        if self.max_samples < self.min_samples:
            raise ValueError("max_samples must be >= min_samples")
        if self.stable_steps_required < 1:
            raise ValueError("stable_steps_required must be at least 1")
        if not (
            math.isfinite(self.floor_min_bpm)
            and math.isfinite(self.ceiling_max_bpm)
            and 0 < self.floor_min_bpm < self.ceiling_max_bpm
        ):
            raise ValueError("baseline limits must be positive and increasing")
        for name in ("max_mean_delta_bpm", "max_std_bpm", "min_half_width_bpm", "std_multiplier"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.min_half_width_bpm == 0:
            raise ValueError("min_half_width_bpm must be positive")

    @staticmethod
    def _mean(values: List[float]) -> float:
        return sum(values) / len(values)

    @staticmethod
    def _std(values: List[float], mean_val: float) -> float:
        if len(values) < 2:
            return 0.0
        var = sum((x - mean_val) ** 2 for x in values) / len(values)
        return math.sqrt(var)

    def feed(self, hr_bpm: float) -> dict:
        """Feed one automatic HR reading; returns status, rolling mean, std, and profile if ready."""
        val = float(hr_bpm)
        if not math.isfinite(val) or val <= 0:
            raise ValueError("hr_bpm must be a positive finite number")
        if not self.floor_min_bpm <= val <= self.ceiling_max_bpm:
            raise ValueError(
                f"hr_bpm must be between {self.floor_min_bpm} and {self.ceiling_max_bpm} BPM for calibration"
            )

        self.samples.append(val)
        mean_now = self._mean(self.samples)
        std_now = self._std(self.samples, mean_now)

        if self._means:
            delta_mean = abs(mean_now - self._means[-1])
        else:
            delta_mean = math.inf

        self._means.append(mean_now)

        if len(self.samples) >= 2 and delta_mean <= self.max_mean_delta_bpm and std_now <= self.max_std_bpm:
            self._stable_streak += 1
        else:
            self._stable_streak = 0

        if len(self.samples) >= self.min_samples and self._stable_streak >= self.stable_steps_required:
            self._converged = True
        elif len(self.samples) >= self.max_samples:
            self._converged = True

        profile = self.build_profile() if self._converged else None
        return {
            "count": len(self.samples),
            "hr_bpm": val,
            "mean_bpm": round(mean_now, 2),
            "std_bpm": round(std_now, 2),
            "delta_mean_bpm": round(delta_mean, 2) if math.isfinite(delta_mean) else None,
            "stable_streak": self._stable_streak,
            "converged": self._converged,
            "profile": profile,
        }

    def build_profile(self, label: str = "customized") -> PatientProfile:
        if not self.samples:
            raise ValueError("cannot build profile without samples")
        mean_val = self._mean(self.samples)
        std_val = self._std(self.samples, mean_val)
        if not self.floor_min_bpm <= mean_val <= self.ceiling_max_bpm:
            raise ValueError(
                f"baseline mean must be between {self.floor_min_bpm} and {self.ceiling_max_bpm} BPM"
            )
        half_width = max(self.min_half_width_bpm, self.std_multiplier * std_val)

        low_bpm = max(self.floor_min_bpm, mean_val - half_width)
        high_bpm = min(self.ceiling_max_bpm, mean_val + half_width)

        return PatientProfile(
            label=label,
            rest_min_bpm=round(low_bpm, 1),
            rest_max_bpm=round(high_bpm, 1),
            persist_seconds=self.persist_seconds,
        )


def _say(text: str) -> None:
    """print() that never fails on a console that cannot show some characters (Windows cp1252)."""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", "replace").decode("ascii"))


def run_auto_patient_flow(
    stream_hr: Iterable[float],
    persist_seconds: float = 10.0,
) -> tuple[Optional[PatientProfile], Optional[EmergencyDetector]]:
    """Automatically feed stream readings until mean stabilizes, then return calibrated detector."""
    learner = AutoBaselineLearner(persist_seconds=persist_seconds)
    for bpm in stream_hr:
        info = learner.feed(bpm)
        _say(
            f"reading #{info['count']}: hr={info['hr_bpm']} | "
            f"mean={info['mean_bpm']} | std={info['std_bpm']} | "
            f"stable={info['stable_streak']}/{learner.stable_steps_required}"
        )
        if info["converged"]:
            profile = info["profile"]
            detector = EmergencyDetector(profile=profile)
            _say(
                f"--> mean is stable. learned resting range: "
                f"[{profile.rest_min_bpm} - {profile.rest_max_bpm}] BPM"
            )
            return profile, detector

    profile = learner.build_profile()
    return profile, EmergencyDetector(profile=profile)
