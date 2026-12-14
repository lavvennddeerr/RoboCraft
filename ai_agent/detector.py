"""Decide, window by window, whether the wearer may be in danger.

One heart-rate estimate is not enough: the estimate can be wrong (movement, loose strap, no
skin contact), and a high pulse is normal during exercise. So the detector asks four things:
1. Is the signal clear enough to trust?     No  -> "remeasure" (never an alert).
2. What is the wearer doing? The accelerometer decides:
   - "exercise": the wrist is moving                 -> exercise limits (50-180 BPM)
   - "recovery": up to 3 min after real exercise     -> still the exercise limits
   - "rest":     otherwise                           -> resting range (40-120 BPM, or the patient's)
3. Is the pulse outside the limits for that activity?   No  -> "normal".
4. Has it stayed that way for a while?                   No  -> "watching". Yes -> "alert".

Only movement that lasts (min_exercise_seconds) counts as exercise for the recovery time, so a
short jolt of the arm cannot hide a real problem at rest for 3 minutes. And the exercise limits
last only while the pulse comes down as expected: one minute after exercise it must have dropped
at least 12 BPM, or the resting range applies again (see context.py).

With a judge (the local LLM, see context.py), the detector hands it the facts about the
situation a few seconds before it would check on the wearer. "watch_quietly" delays the check
by at most hold_seconds; code overrides it when a reliable reading is far outside the limits or
getting worse.

An "alert" starts the agent's countdown. The detector then stays latched ("alert_open") until
dismiss() is called, so one emergency does not create a stream of alerts. After the wearer says
"I'm OK" (dismiss), it stays quiet for cooldown_seconds, unless the pulse moves a further
snooze_break_bpm out of range.

This is a prototype rule set, not a clinically validated device. Run
    python -m ai_agent.detector
to see it work on generated scenarios, and ai_agent.evaluate_detector for real recordings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

from ai_agent.context import (
    ContextFacts,
    ContextTracker,
    Judgement,
    final_judgement,
    is_mild_at_rest,
    mild_judgement,
)
from ai_agent.models import PatientProfile
from data_processing.features import features_from_window
from data_processing.hr_estimator import window_heart_rate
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
# Wording for windows judged with the exercise limits (moving, or recovering after exercise).
EXERCISE_MESSAGES = {
    "watching": "Unusual heart rate for exercise. Checking whether it continues.",
    "alert": "Heart rate stayed outside the safe range for exercise.",
}
ACTIVITIES = ("rest", "exercise", "recovery")


@dataclass(frozen=True)
class DetectorConfig:
    # high_hr_bpm: the AHA defines tachycardia as a resting rate over 100 BPM. We use a higher
    # value on purpose, to cut false alarms. This is our design choice, not a medical rule.
    high_hr_bpm: float = 120.0
    low_hr_bpm: float = 40.0
    # Limits while the wrist is moving, and while recovering after exercise. Team design choice.
    exercise_low_hr_bpm: float = 50.0
    exercise_high_hr_bpm: float = 180.0
    # After exercise stops, the exercise limits stay for this long (the pulse comes down slowly).
    recovery_seconds: float = 180.0
    # Movement must last this long to count as exercise for the recovery time; a short jolt of
    # the arm (or getting up) must not switch a real problem at rest to the wider exercise
    # limits. Measured from the first to the last moving window, so 1 min of exercise in 2 s
    # windows spans 58 s: 45 s keeps a minute of exercise counted with room to spare.
    min_exercise_seconds: float = 45.0
    # After exercise the pulse must come down (context.py); if not, the resting range applies.
    check_recovery: bool = True
    # With a judge: ask it this long before the check is due, and let "watch_quietly" delay the
    # check by at most hold_seconds (one more persist period).
    ask_ahead_seconds: float = 6.0
    hold_seconds: float = 30.0
    # A pulse only a little above the RESTING limit (no forced-check rule) is watched silently
    # for up to this long from the start of the episode, and the wearer is asked once only if it
    # is still high. The judge is asked again every mild_recheck_seconds and may ask earlier only
    # when code confirms it is getting worse. At or below persist_seconds: no silent watch.
    mild_watch_seconds: float = 120.0
    mild_recheck_seconds: float = 20.0
    # With a selected person only: in that silent watch, a pulse close to what their learned
    # model expects (within PersonalLimits.close_bpm) is watched silently up to this long instead.
    close_watch_seconds: float = 240.0
    # How long the pulse must stay abnormal. 30 s keeps a demo short. Apple's own watch example
    # waits until the wearer has been inactive for 10 minutes, which is far fewer false alarms.
    persist_seconds: float = 30.0
    gap_seconds: float = 20.0  # unreadable windows shorter than this do not restart the timer
    # Windows that arrive slowly (a browser tab in the background sends about one a minute): an
    # abnormal reading right after another one, with no reading in between, continues the same
    # stretch even after more than gap_seconds, up to this long. So a pulse that stays high is
    # still asked about and counts as one episode. A longer silence starts a new stretch.
    slow_window_seconds: float = 90.0
    signal_lost_seconds: float = 60.0
    cooldown_seconds: float = 600.0  # after "I'm OK" (dismissed alert), stay quiet this long
    # ...unless the pulse goes this much further out of range than when the alert was dismissed.
    snooze_break_bpm: float = 20.0
    # Switches used only to measure what each check is worth (see evaluate_detector.py).
    require_rest: bool = True
    require_quality: bool = True
    limits: QualityLimits = field(default_factory=QualityLimits)
    patient_profile: PatientProfile | None = None

    def __post_init__(self) -> None:
        if not self.low_hr_bpm < self.high_hr_bpm:
            raise ValueError("low_hr_bpm must be below high_hr_bpm")
        if not self.exercise_low_hr_bpm < self.exercise_high_hr_bpm:
            raise ValueError("exercise_low_hr_bpm must be below exercise_high_hr_bpm")
        for name in (
            "persist_seconds", "gap_seconds", "signal_lost_seconds", "cooldown_seconds",
            "snooze_break_bpm", "recovery_seconds", "min_exercise_seconds",
            "ask_ahead_seconds", "hold_seconds", "mild_watch_seconds", "mild_recheck_seconds",
            "close_watch_seconds", "slow_window_seconds",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")


@dataclass(frozen=True)
class Reading:
    """What the detector needs from one window."""

    time: datetime  # must include a time zone
    hr_bpm: float
    movement_g: float
    concentration: float
    # The pulse the selected person's learned model expects now (None: Default, no person).
    expected_bpm: float | None = None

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
    activity: str = "rest"  # one of ACTIVITIES: which limits this window was judged by


def _excess(hr: float, limits: tuple[float, float]) -> float:
    """How far the pulse is outside (low, high), in BPM; 0 when inside."""
    low, high = limits
    return max(hr - high, low - hr, 0.0)


class EmergencyDetector:
    def __init__(
        self,
        config: DetectorConfig = DetectorConfig(),
        profile: PatientProfile | None = None,
        judge=None,
    ) -> None:
        self.config = config
        self.profile = profile if profile is not None else config.patient_profile
        # judge(facts, episode) -> Judgement or None (pending). None: no judge, check at 30 s.
        self.judge = judge
        # A selected person's PersonalLimits (close_bpm, gap_bpm); None = Default: none of the
        # personal rules apply and the detector behaves exactly as without a person.
        self.personal = None
        self.reset()

    def active_range(self) -> tuple[float, float]:
        """Return (low_bpm, high_bpm) for the active patient profile or default config."""
        if self.profile is not None:
            return (self.profile.rest_min_bpm, self.profile.rest_max_bpm)
        return (self.config.low_hr_bpm, self.config.high_hr_bpm)

    def exercise_range(self) -> tuple[float, float]:
        return (self.config.exercise_low_hr_bpm, self.config.exercise_high_hr_bpm)

    def range_for(self, activity: str) -> tuple[float, float]:
        """The limits used for an activity: resting range at rest, exercise limits otherwise."""
        return self.active_range() if activity == "rest" else self.exercise_range()

    def active_persist_seconds(self) -> float:
        if self.profile is not None and self.profile.persist_seconds is not None:
            return self.profile.persist_seconds
        return self.config.persist_seconds

    def reset(self, keep_history: bool = False) -> None:
        """Forget everything (new session). keep_history keeps the last hour of readings (for
        the episode count and trends) when only a finished case is closed."""
        if not keep_history or not hasattr(self, "context"):
            self.context = ContextTracker()
        self.facts: ContextFacts | None = None  # facts for the latest window
        self.judgement: Judgement | None = None  # the latest decision about an episode...
        self.judgement_facts: ContextFacts | None = None  # ...and the facts it was based on
        self._judged_episode: datetime | None = None
        self._since: datetime | None = None  # start of the current abnormal stretch
        self._last_abnormal: datetime | None = None
        self._unreadable_since: datetime | None = None
        self._readable_since: datetime | None = None
        self._open = False
        self._quiet_until: datetime | None = None
        self._snooze_excess = 0.0  # how far out of range the pulse was when "I'm OK" was said
        self._last_excess = 0.0  # how far out of range the latest clear reading was
        self._last_time: datetime | None = None
        self._previous_time: datetime | None = None
        self._moving_since: datetime | None = None  # start of the current stretch of movement
        self._last_moving: datetime | None = None
        self._recovery_until: datetime | None = None  # exercise limits apply until then
        self._limits = self.active_range()
        self.activity = "rest"  # activity of the latest reading with a clear signal
        self._expected: float | None = None  # the selected person's expected pulse, this window
        self._gap_since: datetime | None = None  # start of a large gap inside the limits
        self._gap_last: datetime | None = None

    def set_personal(self, limits) -> None:
        """Select a person's limits (None: Default). Any silent watch of a gap starts again."""
        self.personal = limits
        self._gap_since = self._gap_last = None

    def dismiss(self, now: datetime | None = None) -> None:
        """Close the open alert because the wearer said "I'm OK".

        Stays quiet for cooldown_seconds, so a person who is fine is not asked again and again,
        unless the pulse moves snooze_break_bpm further out of range than it was at that moment.
        (A case where help was requested is closed with reset() instead: no quiet time.)
        """
        now = now or self._last_time
        self._open = False
        self._since = self._last_abnormal = self._unreadable_since = self._readable_since = None
        self._gap_since = self._gap_last = None
        self._snooze_excess = self._last_excess
        self._quiet_until = (
            now + timedelta(seconds=self.config.cooldown_seconds) if now else None
        )

    def _track_activity(self, time: datetime, moving: bool) -> str:
        """Which limits apply now: moving -> "exercise"; shortly after lasting exercise ->
        "recovery"; otherwise "rest". Short pauses (under gap_seconds) do not end a stretch."""
        if moving:
            if self._last_moving is None or (time - self._last_moving).total_seconds() > self.config.gap_seconds:
                self._moving_since = time
            self._last_moving = time
            if (time - self._moving_since).total_seconds() >= self.config.min_exercise_seconds:
                self._recovery_until = time + timedelta(seconds=self.config.recovery_seconds)
            return "exercise"
        if self._recovery_until is not None and time < self._recovery_until:
            return "recovery"
        return "rest"

    def update(self, reading: Reading) -> Decision:
        if self._last_time is not None and reading.time < self._last_time:
            raise ValueError("readings must arrive in time order")
        self._previous_time = self._last_time  # the reading before this one (any kind)
        self._last_time = reading.time
        hr = reading.hr_bpm
        self._expected = (
            reading.expected_bpm
            if self.personal is not None and reading.expected_bpm is not None
            and math.isfinite(reading.expected_bpm)
            else None
        )

        quality = assess(reading.movement_g, reading.concentration, self.config.limits)
        if not self.config.require_quality and quality.reason == "no_clear_pulse":
            quality = replace(quality, reliable=True, reason="ok")
        if not math.isfinite(hr):
            quality = replace(quality, reliable=False, reason="invalid_values")

        if quality.reliable:
            # The movement is real even when the case is open: keep track of the activity.
            if self.config.require_rest:
                self.activity = self._track_activity(reading.time, not quality.at_rest)
            else:
                self.activity = "rest"  # switch for evaluate_detector: resting range always
            self.context.add(reading.time, hr, reading.movement_g, self.activity)
            self._limits = self.range_for(self.activity)
            if (
                self.activity == "recovery"
                and self.config.check_recovery
                and self.context.recovery(reading.time)[0] == "not_coming_down"
            ):
                self._limits = self.active_range()  # the pulse is not coming down: resting range
            self._last_excess = _excess(hr, self._limits)
        else:
            self.context.add(reading.time, None, reading.movement_g, self.activity)
        self.facts = self.context.facts(
            reading.time, self.activity, self._limits,
            self._last_excess if quality.reliable else 0.0, self._since, self._expected,
        )

        if self._open:
            return self._decision("alert_open", "alert_open", hr, activity=self.activity)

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

        decision = self._judge(reading)
        if lost_label and decision.status == "normal":
            return self._decision("signal_lost", "no_clear_pulse", hr, activity=self.activity)
        return decision

    def _judge(self, reading: Reading) -> Decision:
        """Decide for a window whose signal is clear enough to use."""
        hr = reading.hr_bpm
        activity = self.activity
        excess = self._last_excess
        # Only at rest: while moving the pulse is expected to be high, and just after exercise
        # the forced "not coming down" rule already watches the pulse.
        if excess <= 0 and self._expected is not None and activity == "rest":
            gap_decision = self._watch_gap(reading)
            if gap_decision is not None:
                return gap_decision
        if excess > 0 or activity != "rest":
            self._gap_since = self._gap_last = None  # the limits (or exercise) decide from here
        if excess <= 0:
            if activity == "exercise":
                # A fast pulse while moving is expected. Do not restart a resting-problem timer:
                # a short jolt of the arm must not hide a problem that continues at rest.
                return self._decision("normal", "moving", hr, activity=activity)
            self._since = self._last_abnormal = None
            reason = "recovering" if activity == "recovery" else "within_range"
            return self._decision("normal", reason, hr, activity=activity)

        if (
            self._quiet_until is not None
            and reading.time < self._quiet_until
            and excess < self._snooze_excess + self.config.snooze_break_bpm
        ):
            self._since = self._last_abnormal = None
            return self._decision("normal", "snoozed", hr, activity=activity)

        gap = (
            (reading.time - self._last_abnormal).total_seconds()
            if self._last_abnormal is not None
            else math.inf
        )
        # Slow windows: nothing arrived in between, so nothing said the pulse came back.
        slow = (
            self._last_abnormal is not None
            and self._last_abnormal == self._previous_time
            and gap <= self.config.slow_window_seconds
        )
        if self._since is None or (gap > self.config.gap_seconds and not slow):
            self._since = reading.time
        self._last_abnormal = reading.time
        self.context.note_abnormal(reading.time, continues=slow)
        self.facts = self.context.facts(
            reading.time, activity, self._limits, excess, self._since, self._expected
        )

        seconds = (reading.time - self._since).total_seconds()
        persist_seconds = self.active_persist_seconds()
        if (
            activity == "rest"
            and self.config.mild_watch_seconds > persist_seconds
            and is_mild_at_rest(self.facts)
        ):
            watch = self.config.mild_watch_seconds
            gap = self.facts.gap_bpm
            if self.personal is not None and gap is not None and abs(gap) <= self.personal.close_bpm:
                watch = max(watch, self.config.close_watch_seconds)  # as this person expects
            return self._watch_silently(
                hr, seconds, persist_seconds, activity, watch,
                end_text="still above the limit after {:.0f} s of silent watching",
            )
        hold = False
        if seconds >= persist_seconds - self.config.ask_ahead_seconds:
            hold = self._watch_quietly()
        if seconds >= persist_seconds:
            if hold and seconds < persist_seconds + self.config.hold_seconds:
                return self._decision("watching", "watching_quietly", hr, seconds, activity)
            self._open = True
            return self._decision("alert", "persistent_abnormal_hr", hr, seconds, activity)
        return self._decision("watching", "abnormal_hr", hr, seconds, activity)

    def _watch_gap(self, reading: Reading) -> Decision | None:
        """A selected person, not moving, pulse inside the limits but far above what their model
        expects: watched silently like a pulse a little over the limit. None: no such gap now.

        A dip below the gap shorter than gap_seconds does not restart the watch. The forced rules
        are about the limits: as soon as the pulse leaves them, the usual checks take over."""
        time, hr = reading.time, reading.hr_bpm
        snoozed = self._quiet_until is not None and time < self._quiet_until
        gap = hr - self._expected
        if snoozed or gap < self.personal.gap_bpm:
            if (
                not snoozed and self._gap_since is not None and self._gap_last is not None
                and (time - self._gap_last).total_seconds() <= self.config.gap_seconds
            ):
                seconds = (time - self._gap_since).total_seconds()
                return self._decision("watching", "watching_gap", hr, seconds, self.activity)
            self._gap_since = self._gap_last = None
            return None
        if self._gap_since is None:
            self._gap_since = time
            self.context.start_episode(time)
        self._gap_last = time
        self._since = self._last_abnormal = None  # not an episode outside the limits
        self.facts = self.context.facts(
            time, self.activity, self._limits, 0.0, self._gap_since, self._expected, gap_watch=True
        )
        seconds = (time - self._gap_since).total_seconds()
        return self._watch_silently(
            hr, seconds, self.active_persist_seconds(), self.activity,
            self.config.mild_watch_seconds, episode=self._gap_since, rules=False,
            end_text="still far above the pulse expected for this person after {:.0f} s of silent watching",
            watching="watching_gap", alert="unexplained_gap",
        )

    def _watch_silently(
        self, hr: float, seconds: float, persist_seconds: float, activity: str, watch_seconds: float,
        end_text: str, episode: datetime | None = None, rules: bool = True,
        watching: str = "watching_silently", alert: str = "persistent_abnormal_hr",
    ) -> Decision:
        """Do not ask yet. The judge is asked again every mild_recheck_seconds; its "check now"
        counts only when code confirms the pulse is getting worse. Still there after
        watch_seconds: ask once. Back in range (or back to expected): never asked."""
        facts = self.facts
        episode = episode if episode is not None else self._since
        answer = None
        first_ask = max(0.0, persist_seconds - self.config.ask_ahead_seconds)
        if self.judge is not None and seconds >= first_ask:
            step = self.config.mild_recheck_seconds
            round_number = int((seconds - first_ask) // step) if step > 0 else 0
            try:
                answer = self.judge(facts, (episode, round_number))
            except Exception:
                answer = None  # a broken judge never makes the watch ask early
        decided = mild_judgement(facts, answer, rules)
        if decided is not None:
            self._record(decided, facts, episode)
        if seconds >= persist_seconds and decided is not None and decided.verdict == "check_now":
            self._open = True
            return self._decision("alert", alert, hr, seconds, activity)
        if seconds >= watch_seconds:
            self._record(
                Judgement(facts.state, "check_now", end_text.format(watch_seconds), "code rule"),
                facts, episode,
            )
            self._open = True
            return self._decision("alert", alert, hr, seconds, activity)
        return self._decision("watching", watching, hr, seconds, activity)

    def _watch_quietly(self) -> bool:
        """Ask the judge about this episode; True when it may still be watched quietly.

        The code rules are checked again at every window, so a pulse that goes far outside the
        limits or gets worse while being watched quietly is checked at once."""
        facts = self.facts
        forced = final_judgement(facts, None)  # the code rules alone
        if forced is not None and facts.side == "below":  # never watched quietly: do not ask
            self._record(forced, facts)
            return False
        answer = None
        if self.judge is not None:
            # Asked even while a rule fires: in the background, so the answer is ready if the
            # rule stops firing before the check is due.
            try:
                answer = self.judge(facts, self._since)
            except Exception:
                answer = Judgement(facts.state, "check_now", "LLM fallback: judge failed", "fallback")
        if forced is not None:
            self._record(forced, facts)
            return False
        if self.judge is None:
            return False
        decided = final_judgement(facts, answer)
        if decided is None:  # the answer is not ready yet: wait, within hold_seconds
            return True
        self._record(decided, facts)
        return decided.verdict == "watch_quietly"

    def _record(self, judgement: Judgement, facts: ContextFacts, episode: datetime | None = None) -> None:
        """Keep the latest decision with the very facts it used (shown on the watch page)."""
        self.judgement, self.judgement_facts = judgement, facts
        self._judged_episode = episode if episode is not None else self._since

    def _unreadable(self, time: datetime, reason: str, hr: float) -> Decision:
        if self._unreadable_since is None:
            self._unreadable_since = time
        lost = (time - self._unreadable_since).total_seconds() >= self.config.signal_lost_seconds
        return self._decision("signal_lost" if lost else "remeasure", reason, hr, activity=self.activity)

    @staticmethod
    def _decision(
        status: str, reason: str, hr: float, seconds: float = 0.0, activity: str = "rest"
    ) -> Decision:
        message = MESSAGES[status]
        if activity != "rest":
            message = EXERCISE_MESSAGES.get(status, message)
        return Decision(status, reason, message, hr, seconds, activity)


def reading_from_window(window: SensorWindow, estimator) -> Reading:
    """Turn a watch window into a Reading. The estimator is a HeartRateEstimator."""
    values = features_from_window(window)
    movement, concentration = inputs_from_features(values)
    return Reading(
        time=datetime.fromisoformat(window.timestamp),
        hr_bpm=window_heart_rate(estimator, window, values),
        movement_g=movement,
        concentration=concentration,
    )


# ---- demo on generated windows --------------------------------------------------------------
DEMO_SCENARIOS = {
    "resting person": [(120, "rest")],
    "exercise (fast pulse, moving)": [(120, "exercise")],
    "10 s spike at rest, then normal": [(10, "high_hr_at_rest"), (60, "rest")],
    "fast pulse at rest, keeps going": [(60, "high_hr_at_rest")],
    "exercise, then stops, pulse stays high": [(60, "exercise"), (240, "high_hr_at_rest")],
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