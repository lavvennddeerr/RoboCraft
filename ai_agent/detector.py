"""Decide, window by window, whether the wearer may be in danger.

One heart-rate estimate is not enough: the estimate can be wrong (movement, loose strap, no
skin contact), and a high pulse is normal during exercise. So the detector asks four things:
1. Is the signal clear enough to trust?     No  -> "remeasure" (never an alert).
2. Is the wrist at rest?                   No  -> a fast pulse is expected (exercise).
3. Is the pulse outside the safe range?     No  -> "normal".
4. Has it stayed that way for a while?      No  -> "watching". Yes -> "alert".

An "alert" starts the agent's countdown. The detector then stays latched ("alert_open") until
dismiss() is called, so one emergency does not create a stream of alerts.

This is a prototype rule set, not a clinically validated device. Run
    python -m ai_agent.detector
to see it work on generated scenarios, and ai_agent.evaluate_detector for real recordings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

from ai_agent.models import PatientProfile
from data_processing.features import features_from_window
from data_processing.signal_quality import QualityLimits, assess, inputs_from_features
from shared.sensor_window import SensorWindow

STATUSES = ("normal", "watching", "remeasure", "signal_lost", "alert", "alert_open")
MESSAGES = {
    "normal": "Heart rate looks fine.",
    "watching": "Unusual heart rate at rest. Checking whether it continues.",
    "remeasure": "Cannot read the pulse clearly. Keep your arm still and the watch snug.",
    "signal_lost": "No clear pulse for a while. Is the watch on your wrist?",
    "alert": "Heart rate stayed outside the safe range while at rest.",
    "alert_open": "An alert is already open.",
}


@dataclass(frozen=True)
class DetectorConfig:
    # high_hr_bpm: the AHA defines tachycardia as a resting rate over 100 BPM. We use a higher
    # value on purpose, to cut false alarms. This is our design choice, not a medical rule.
    high_hr_bpm: float = 120.0
    low_hr_bpm: float = 40.0
    # How long the pulse must stay abnormal. 30 s keeps a demo short. Apple's own watch example
    # waits until the wearer has been inactive for 10 minutes, which is far fewer false alarms.
    persist_seconds: float = 30.0
    gap_seconds: float = 20.0  # unreadable windows shorter than this do not restart the timer
    signal_lost_seconds: float = 60.0
    cooldown_seconds: float = 300.0  # after a dismissed alert, stay quiet this long
    # Switches used only to measure what each check is worth (see evaluate_detector.py).
    require_rest: bool = True
    require_quality: bool = True
    limits: QualityLimits = field(default_factory=QualityLimits)
    patient_profile: PatientProfile | None = None

    def __post_init__(self) -> None:
        if not self.low_hr_bpm < self.high_hr_bpm:
            raise ValueError("low_hr_bpm must be below high_hr_bpm")
        for name in ("persist_seconds", "gap_seconds", "signal_lost_seconds", "cooldown_seconds"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")


@dataclass(frozen=True)
class Reading:
    """What the detector needs from one window."""

    time: datetime  # must include a time zone
    hr_bpm: float
    movement_g: float
    concentration: float

    def __post_init__(self) -> None:
        if self.time.tzinfo is None:
            raise ValueError("time must include a time zone")


@dataclass(frozen=True)
class Decision:
    status: str  # one of STATUSES
    reason: str  # short code, for logs and tests
    message: str  # text that may be shown to the wearer
    hr_bpm: float
    seconds_abnormal: float = 0.0


class EmergencyDetector:
    def __init__(
        self,
        config: DetectorConfig = DetectorConfig(),
        profile: PatientProfile | None = None,
    ) -> None:
        self.config = config
        self.profile = profile if profile is not None else config.patient_profile
        self.reset()

    def active_range(self) -> tuple[float, float]:
        """Return (low_bpm, high_bpm) for the active patient profile or default config."""
        if self.profile is not None:
            return (self.profile.rest_min_bpm, self.profile.rest_max_bpm)
        return (self.config.low_hr_bpm, self.config.high_hr_bpm)

    def active_persist_seconds(self) -> float:
        if self.profile is not None and self.profile.persist_seconds is not None:
            return self.profile.persist_seconds
        return self.config.persist_seconds

    def reset(self) -> None:
        """Forget everything (new session)."""
        self._since: datetime | None = None  # start of the current abnormal stretch
        self._last_abnormal: datetime | None = None
        self._unreadable_since: datetime | None = None
        self._readable_since: datetime | None = None
        self._open = False
        self._quiet_until: datetime | None = None
        self._last_time: datetime | None = None

    def dismiss(self, now: datetime | None = None) -> None:
        """Close the open alert (the wearer said "I'm fine", or the case ended).

        Stays quiet for cooldown_seconds, so a person who just exercised is not asked again at once.
        """
        now = now or self._last_time
        self._open = False
        self._since = self._last_abnormal = self._unreadable_since = self._readable_since = None
        self._quiet_until = (
            now + timedelta(seconds=self.config.cooldown_seconds) if now else None
        )

    def update(self, reading: Reading) -> Decision:
        if self._last_time is not None and reading.time < self._last_time:
            raise ValueError("readings must arrive in time order")
        self._last_time = reading.time
        hr = reading.hr_bpm

        if self._open:
            return self._decision("alert_open", "alert_open", hr)

        quality = assess(reading.movement_g, reading.concentration, self.config.limits)
        if not self.config.require_quality and quality.reason == "no_clear_pulse":
            quality = replace(quality, reliable=True, reason="ok")
        if not math.isfinite(hr):
            quality = replace(quality, reliable=False, reason="invalid_values")

        if not quality.reliable:
            self._readable_since = None
            return self._unreadable(reading.time, quality.reason, hr)

        lost_label = False
        if self._unreadable_since is not None:
            if self._readable_since is None:
                self._readable_since = reading.time
            readable = (reading.time - self._readable_since).total_seconds()
            if readable >= self.config.gap_seconds:
                self._unreadable_since = self._readable_since = None
            elif (reading.time - self._unreadable_since).total_seconds() >= self.config.signal_lost_seconds:
                lost_label = True

        decision = self._judge(reading, quality)
        if lost_label and decision.status == "normal":
            return self._decision("signal_lost", "no_clear_pulse", hr)
        return decision

    def _judge(self, reading: Reading, quality) -> Decision:
        """Decide for a window whose signal is clear enough to use."""
        hr = reading.hr_bpm
        low_hr, high_hr = self.active_range()
        outside = hr > high_hr or hr < low_hr
        if not outside:
            self._since = self._last_abnormal = None
            return self._decision("normal", "within_range", hr)

        if self.config.require_rest and not quality.at_rest:
            return self._decision("normal", "moving", hr)

        if self._quiet_until is not None and reading.time < self._quiet_until:
            self._since = self._last_abnormal = None
            return self._decision("normal", "snoozed", hr)

        gap = (
            (reading.time - self._last_abnormal).total_seconds()
            if self._last_abnormal is not None
            else math.inf
        )
        if self._since is None or gap > self.config.gap_seconds:
            self._since = reading.time
        self._last_abnormal = reading.time

        seconds = (reading.time - self._since).total_seconds()
        persist_seconds = self.active_persist_seconds()
        if seconds >= persist_seconds:
            self._open = True
            return self._decision("alert", "persistent_abnormal_hr", hr, seconds)
        return self._decision("watching", "abnormal_hr", hr, seconds)

    def _unreadable(self, time: datetime, reason: str, hr: float) -> Decision:
        if self._unreadable_since is None:
            self._unreadable_since = time
        lost = (time - self._unreadable_since).total_seconds() >= self.config.signal_lost_seconds
        return self._decision("signal_lost" if lost else "remeasure", reason, hr)

    @staticmethod
    def _decision(status: str, reason: str, hr: float, seconds: float = 0.0) -> Decision:
        return Decision(status, reason, MESSAGES[status], hr, seconds)


def reading_from_window(window: SensorWindow, estimator) -> Reading:
    """Turn a watch window into a Reading. The estimator is a HeartRateEstimator."""
    values = features_from_window(window)
    movement, concentration = inputs_from_features(values)
    return Reading(
        time=datetime.fromisoformat(window.timestamp),
        hr_bpm=estimator.estimate_features(values),
        movement_g=movement,
        concentration=concentration,
    )


# ---- demo on generated windows --------------------------------------------------------------
DEMO_SCENARIOS = {
    "resting person": [(120, "rest")],
    "exercise (fast pulse, moving)": [(120, "exercise")],
    "10 s spike at rest, then normal": [(10, "high_hr_at_rest"), (60, "rest")],
    "fast pulse at rest, keeps going": [(60, "high_hr_at_rest")],
    "exercise, then stops, pulse stays high": [(60, "exercise"), (60, "high_hr_at_rest")],
    "watch gets no pulse": [(90, "no_signal")],
}
STEP_SECONDS = 2  # a new window every 2 s, like the replayed recordings


def main() -> None:
    from data_processing.hr_estimator import HeartRateEstimator
    from data_processing.synthetic import SCENARIOS, make_window

    estimator = HeartRateEstimator()
    start = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    print("Generated signals (NOT human recordings). The pulse comes from the trained model.\n")
    for title, parts in DEMO_SCENARIOS.items():
        detector = EmergencyDetector()
        print(f"== {title}")
        previous, elapsed, alert_at, seed = None, 0, None, 0
        for seconds, name in parts:
            for _ in range(0, seconds, STEP_SECONDS):
                window = make_window(
                    **SCENARIOS[name],
                    seed=seed,
                    timestamp=(start + timedelta(seconds=elapsed)).isoformat(),
                )
                reading = reading_from_window(window, estimator)
                decision = detector.update(reading)
                if decision.status != previous:
                    print(
                        f"  t={elapsed:>3}s  {decision.status:<11} pulse={reading.hr_bpm:6.1f}  "
                        f"movement={reading.movement_g:.2f} g  clarity={reading.concentration:.2f}"
                    )
                    previous = decision.status
                if decision.status == "alert" and alert_at is None:
                    alert_at = elapsed
                seed += 1
                elapsed += STEP_SECONDS
        print(f"  -> {'ALERT at t=' + str(alert_at) + ' s' if alert_at is not None else 'no alert'}\n")


if __name__ == "__main__":
    main()