import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from ai_agent.detector import (
    DetectorConfig,
    EmergencyDetector,
    Reading,
    reading_from_window,
)
from data_processing.synthetic import make_window

START = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

# Clear pulse at rest, normal pulse -> nothing should happen.
REST = {"hr_bpm": 72, "movement_g": 0.01, "concentration": 0.5}
HIGH_AT_REST = {"hr_bpm": 150, "movement_g": 0.01, "concentration": 0.5}
LOW_AT_REST = {"hr_bpm": 35, "movement_g": 0.01, "concentration": 0.5}
EXERCISE = {"hr_bpm": 150, "movement_g": 0.4, "concentration": 0.5}
NO_PULSE = {"hr_bpm": 99, "movement_g": 0.01, "concentration": 0.1}


def run(detector, parts, step=2, start=START, offset=0):
    """Feed (seconds, reading values) parts. Returns [(seconds since start, Decision)]."""
    out, t = [], offset
    for seconds, values in parts:
        for _ in range(0, seconds, step):
            out.append((t, detector.update(Reading(start + timedelta(seconds=t), **values))))
            t += step
    return out


def statuses(results):
    return [decision.status for _, decision in results]


class DetectorTests(unittest.TestCase):
    def test_normal_readings_never_alert(self):
        results = run(EmergencyDetector(), [(600, REST)])
        self.assertEqual(set(statuses(results)), {"normal"})

    def test_fast_pulse_at_rest_alerts_after_persist_seconds(self):
        results = run(EmergencyDetector(), [(60, HIGH_AT_REST)])
        alerts = [t for t, d in results if d.status == "alert"]
        self.assertEqual(alerts, [30])
        self.assertTrue(all(d.status == "watching" for t, d in results if t < 30))
        self.assertTrue(all(d.status == "alert_open" for t, d in results if t > 30))

    def test_low_pulse_at_rest_alerts(self):
        results = run(EmergencyDetector(), [(60, LOW_AT_REST)])
        self.assertIn("alert", statuses(results))

    def test_pulse_exactly_on_the_limit_is_normal(self):
        for hr in (120, 40):
            with self.subTest(hr=hr):
                results = run(EmergencyDetector(), [(120, {**REST, "hr_bpm": hr})])
                self.assertEqual(set(statuses(results)), {"normal"})

    def test_short_spike_does_not_alert(self):
        results = run(EmergencyDetector(), [(10, HIGH_AT_REST), (120, REST)])
        self.assertNotIn("alert", statuses(results))

    def test_spike_timer_restarts_after_normal_reading(self):
        parts = [(20, HIGH_AT_REST), (4, REST), (20, HIGH_AT_REST)]
        self.assertNotIn("alert", statuses(run(EmergencyDetector(), parts)))

    def test_fast_pulse_while_moving_never_alerts(self):
        results = run(EmergencyDetector(), [(1200, EXERCISE)])
        self.assertEqual(set(statuses(results)), {"normal"})
        self.assertEqual(results[0][1].reason, "moving")

    def test_after_exercise_the_exercise_limits_last_3_minutes_then_the_timer_starts(self):
        # Last moving window at t=118, so the exercise limits apply until 118 + 180 = 298 (the
        # pulse comes down as expected); 130 BPM at rest is then a little over the resting range
        # and is watched silently for 120 s before the wearer is asked.
        results = run(EmergencyDetector(), [(120, EXERCISE), *cooling(), (240, resting(130))])
        alerts = [t for t, d in results if d.status == "alert"]
        self.assertEqual(alerts, [118 + 180 + 120])
        self.assertEqual({d.reason for t, d in results if 120 <= t < 298}, {"recovering"})
        self.assertEqual({d.activity for t, d in results if 120 <= t < 298}, {"recovery"})

    def test_short_jolt_does_not_hide_a_real_problem(self):
        parts = [(14, HIGH_AT_REST), (4, EXERCISE), (20, HIGH_AT_REST)]
        self.assertIn("alert", statuses(run(EmergencyDetector(), parts)))

    def test_unclear_pulse_asks_for_remeasure_and_never_alerts(self):
        results = run(EmergencyDetector(), [(50, NO_PULSE)])
        self.assertEqual(set(statuses(results)), {"remeasure"})
        self.assertEqual(results[0][1].reason, "no_clear_pulse")

    def test_long_unclear_pulse_becomes_signal_lost_not_alert(self):
        results = run(EmergencyDetector(), [(120, NO_PULSE)])
        self.assertEqual(statuses(results)[0], "remeasure")
        lost = [t for t, d in results if d.status == "signal_lost"]
        self.assertEqual(lost[0], 60)
        self.assertNotIn("alert", statuses(results))

    def test_a_few_clear_looking_windows_do_not_end_signal_lost(self):
        # Noise can look like a pulse for a moment: 1 readable window in every 20.
        parts = []
        for _ in range(8):
            parts += [(38, NO_PULSE), (2, REST)]
        results = run(EmergencyDetector(), parts)
        statuses_after_a_minute = {d.status for t, d in results if t >= 70}
        self.assertEqual(statuses_after_a_minute, {"signal_lost"})

    def test_steady_clear_signal_ends_signal_lost(self):
        results = run(EmergencyDetector(), [(100, NO_PULSE), (24, REST)])
        self.assertEqual(results[-1][1].status, "normal")
        # still lost during the first seconds of clear signal, normal after 20 s of it
        self.assertEqual(results[100 // 2][1].status, "signal_lost")

    def test_earlier_unreadable_stretch_does_not_delay_an_alert(self):
        results = run(EmergencyDetector(), [(100, NO_PULSE), (60, HIGH_AT_REST)])
        alerts = [t for t, d in results if d.status == "alert"]
        self.assertEqual(alerts, [100 + 30])

    def test_alert_is_not_hidden_by_signal_lost_label(self):
        # unreadable minute, then clear but abnormal windows with one unreadable window in between
        parts = [(80, NO_PULSE), (14, HIGH_AT_REST), (2, NO_PULSE), (30, HIGH_AT_REST)]
        self.assertIn("alert", statuses(run(EmergencyDetector(), parts)))

    def test_clear_blip_in_a_short_unreadable_stretch_is_normal(self):
        results = run(EmergencyDetector(), [(20, NO_PULSE), (2, REST)])
        self.assertEqual(results[-1][1].status, "normal")

    def test_short_unreadable_gap_keeps_the_timer(self):
        parts = [(20, HIGH_AT_REST), (6, NO_PULSE), (10, HIGH_AT_REST)]
        results = run(EmergencyDetector(), parts)
        alerts = [t for t, d in results if d.status == "alert"]
        self.assertEqual(alerts, [30])

    def test_long_unreadable_gap_restarts_the_timer(self):
        parts = [(20, HIGH_AT_REST), (30, NO_PULSE), (20, HIGH_AT_REST)]
        self.assertNotIn("alert", statuses(run(EmergencyDetector(), parts)))

    def test_missing_pulse_value_counts_as_unreadable(self):
        results = run(EmergencyDetector(), [(10, {**REST, "hr_bpm": float("nan")})])
        self.assertEqual(set(statuses(results)), {"remeasure"})

    def test_only_one_alert_until_dismissed(self):
        results = run(EmergencyDetector(), [(600, HIGH_AT_REST)])
        self.assertEqual(statuses(results).count("alert"), 1)

    def test_dismiss_gives_a_quiet_period_then_alerts_again(self):
        detector = EmergencyDetector()
        first = run(detector, [(40, HIGH_AT_REST)])
        self.assertIn("alert", statuses(first))
        detector.dismiss()
        later = run(detector, [(1000, HIGH_AT_REST)], offset=42)
        alerts = [t for t, d in later if d.status == "alert"]
        # quiet until 38 + 600 s (10 minutes), then a fresh 30 s of persistence is needed.
        self.assertEqual(len(alerts), 1)
        self.assertGreaterEqual(alerts[0], 38 + 600 + 30)
        self.assertEqual(
            {d.reason for t, d in later if t < 38 + 600}, {"snoozed"}
        )

    def test_readings_out_of_order_are_rejected(self):
        detector = EmergencyDetector()
        detector.update(Reading(START + timedelta(seconds=10), **REST))
        with self.assertRaises(ValueError):
            detector.update(Reading(START, **REST))

    def test_reading_needs_a_time_zone(self):
        with self.assertRaises(ValueError):
            Reading(datetime(2026, 1, 1), **REST)

    def test_bad_config_is_rejected(self):
        with self.assertRaises(ValueError):
            DetectorConfig(low_hr_bpm=130, high_hr_bpm=120)
        with self.assertRaises(ValueError):
            DetectorConfig(persist_seconds=-1)


class CheckSwitchTests(unittest.TestCase):
    """The switches that evaluate_detector.py turns off one by one."""

    def test_without_persistence_the_first_reading_alerts(self):
        detector = EmergencyDetector(DetectorConfig(persist_seconds=0))
        results = run(detector, [(6, HIGH_AT_REST)])
        self.assertEqual(results[0][1].status, "alert")

    def test_without_rest_check_exercise_alerts(self):
        config = DetectorConfig(persist_seconds=0, require_rest=False)
        self.assertEqual(run(EmergencyDetector(config), [(4, EXERCISE)])[0][1].status, "alert")

    def test_without_quality_check_a_noisy_window_can_alert(self):
        noisy = {**HIGH_AT_REST, "concentration": 0.05}
        config = DetectorConfig(persist_seconds=0, require_quality=False)
        self.assertEqual(run(EmergencyDetector(config), [(4, noisy)])[0][1].status, "alert")
        default = replace(config, require_quality=True)
        self.assertEqual(run(EmergencyDetector(default), [(4, noisy)])[0][1].status, "remeasure")


class StubEstimator:
    def __init__(self, bpm):
        self.bpm = bpm
        self.seen = None

    def estimate_features(self, values):
        self.seen = values
        return self.bpm


class ReadingFromWindowTests(unittest.TestCase):
    def test_reading_carries_time_pulse_movement_and_clarity(self):
        stamp = START.isoformat()
        estimator = StubEstimator(88.0)
        reading = reading_from_window(make_window(72, 0.01, timestamp=stamp), estimator)
        self.assertEqual(reading.time, START)
        self.assertEqual(reading.hr_bpm, 88.0)
        self.assertLess(reading.movement_g, 0.05)
        self.assertGreater(reading.concentration, 0.4)
        self.assertEqual(len(estimator.seen), 17)

    def test_noise_window_gives_low_clarity(self):
        reading = reading_from_window(make_window(0, 0.01), StubEstimator(99.0))
        self.assertLess(reading.concentration, 0.3)

class CustomizedPatientProfileTests(unittest.TestCase):
    def test_custom_higher_rest_ceiling_treats_higher_resting_pulse_as_normal(self):
        from ai_agent.models import PatientProfile

        # Example patient whose resting safe range is 50..155 BPM.
        profile = PatientProfile(label="cardiac_patient_a", rest_min_bpm=50.0, rest_max_bpm=155.0)
        detector = EmergencyDetector(profile=profile)
        results = run(detector, [(60, HIGH_AT_REST)])  # 150 BPM at rest
        self.assertEqual(set(statuses(results)), {"normal"})

    def test_custom_profile_still_alerts_when_exceeding_patient_ceiling(self):
        from ai_agent.models import PatientProfile

        profile = PatientProfile(label="cardiac_patient_a", rest_min_bpm=50.0, rest_max_bpm=135.0)
        detector = EmergencyDetector(profile=profile)
        results = run(detector, [(150, HIGH_AT_REST)])  # 150 BPM > 135 BPM
        alerts = [t for t, d in results if d.status == "alert"]
        self.assertEqual(alerts, [120])  # 15 BPM over: watched silently for 120 s first

    def test_custom_profile_persist_seconds_overrides_config(self):
        from ai_agent.models import PatientProfile

        profile = PatientProfile(
            label="sensitive_patient",
            rest_min_bpm=45.0,
            rest_max_bpm=120.0,
            persist_seconds=10.0,
        )
        detector = EmergencyDetector(profile=profile)
        results = run(detector, [(30, HIGH_AT_REST)])
        alerts = [t for t, d in results if d.status == "alert"]
        self.assertEqual(alerts, [10])

    def test_invalid_patient_profile_is_rejected(self):
        from ai_agent.models import PatientProfile

        with self.assertRaises(ValueError):
            PatientProfile(rest_min_bpm=130.0, rest_max_bpm=120.0)
        with self.assertRaises(ValueError):
            PatientProfile(rest_min_bpm=-5.0, rest_max_bpm=120.0)


def alert_times(results):
    return [t for t, d in results if d.status == "alert"]


def moving(hr):
    return {**EXERCISE, "hr_bpm": hr}


def resting(hr):
    return {**REST, "hr_bpm": hr}


def cooling(start=150.0, end=130.0, seconds=60):
    """After exercise: the pulse at rest comes down from start to end over seconds (2 s steps).
    150 -> 130 in a minute is a 20 BPM drop, more than the 12 BPM expected."""
    steps = seconds // 2
    return [(2, resting(start - (start - end) * (i + 1) / steps)) for i in range(steps)]


class ExerciseLimitTests(unittest.TestCase):
    """While moving the exercise limits (50-180 BPM) apply instead of "anything goes"."""

    def test_defaults_are_50_and_180(self):
        self.assertEqual(EmergencyDetector().exercise_range(), (50.0, 180.0))

    def test_pulse_inside_the_exercise_limits_is_normal(self):
        for hr in (55, 120, 175):
            with self.subTest(hr=hr):
                results = run(EmergencyDetector(), [(600, moving(hr))])
                self.assertEqual(set(statuses(results)), {"normal"})
                self.assertEqual({d.activity for _, d in results}, {"exercise"})

    def test_too_fast_while_moving_alerts_after_30_s(self):
        results = run(EmergencyDetector(), [(60, moving(195))])
        self.assertEqual(alert_times(results), [30])
        alert = next(d for _, d in results if d.status == "alert")
        self.assertEqual(alert.activity, "exercise")
        self.assertIn("exercise", alert.message)

    def test_too_slow_while_moving_alerts_after_30_s(self):
        self.assertEqual(alert_times(run(EmergencyDetector(), [(60, moving(40))])), [30])

    def test_a_short_spike_while_moving_does_not_alert(self):
        parts = [(60, moving(150)), (10, moving(195)), (60, moving(150))]
        self.assertNotIn("alert", statuses(run(EmergencyDetector(), parts)))

    def test_unclear_pulse_while_moving_never_alerts(self):
        noisy = {**moving(200), "concentration": 0.05}
        self.assertNotIn("alert", statuses(run(EmergencyDetector(), [(120, noisy)])))

    def test_range_for_each_activity(self):
        detector = EmergencyDetector()
        self.assertEqual(detector.range_for("rest"), (40.0, 120.0))
        self.assertEqual(detector.range_for("exercise"), (50.0, 180.0))
        self.assertEqual(detector.range_for("recovery"), (50.0, 180.0))

    def test_exercise_limits_must_be_increasing(self):
        with self.assertRaises(ValueError):
            DetectorConfig(exercise_low_hr_bpm=180, exercise_high_hr_bpm=50)


class RecoveryTests(unittest.TestCase):
    """For 3 minutes after lasting exercise the exercise limits still apply."""

    def test_high_pulse_after_exercise_is_normal_for_3_minutes(self):
        results = run(EmergencyDetector(), [(120, EXERCISE), *cooling(), (110, resting(130))])
        self.assertEqual(set(statuses(results)), {"normal"})

    def test_too_fast_even_for_exercise_during_recovery_still_alerts(self):
        results = run(EmergencyDetector(), [(120, EXERCISE), (60, resting(195))])
        self.assertEqual(alert_times(results), [120 + 30])
        self.assertEqual(results[-1][1].activity, "recovery")

    def test_after_recovery_the_resting_range_applies_again(self):
        results = run(EmergencyDetector(), [(120, EXERCISE), (400, REST)])
        self.assertEqual(results[-1][1].activity, "rest")
        self.assertEqual(results[-1][1].reason, "within_range")

    def test_short_movement_does_not_start_recovery(self):
        # 30 s of movement is not exercise: a fast pulse at rest afterwards alerts after 30 s.
        results = run(EmergencyDetector(), [(30, EXERCISE), (60, HIGH_AT_REST)])
        self.assertEqual(alert_times(results), [30 + 30])
        self.assertEqual(results[-1][1].activity, "rest")

    def test_one_minute_of_exercise_counts(self):
        # 30 moving windows (t=0..58) are one minute of exercise: recovery until 58 + 180.
        results = run(EmergencyDetector(), [(60, EXERCISE), *cooling(), (240, resting(130))])
        self.assertEqual(alert_times(results), [58 + 180 + 120])  # 130: silent watch first

    def test_short_pauses_do_not_break_an_exercise_stretch(self):
        # 40 s moving, a 6 s pause, 40 s moving: 86 s of exercise, so recovery follows.
        parts = [(40, EXERCISE), (6, resting(150)), (40, EXERCISE), *cooling(), (40, resting(130))]
        self.assertNotIn("alert", statuses(run(EmergencyDetector(), parts)))

    def test_a_pulse_that_does_not_come_down_after_exercise_is_checked(self):
        # Exercise ends at t=118; one minute later (t=180) the pulse has not dropped 12 BPM, so
        # the resting range applies again and the usual 30 s follow.
        results = run(EmergencyDetector(), [(120, EXERCISE), (120, HIGH_AT_REST)])
        self.assertEqual(alert_times(results), [180 + 30])
        self.assertEqual(results[-1][1].activity, "recovery")

    def test_a_pulse_that_comes_down_too_slowly_is_checked(self):
        # 150 -> 142 in the first minute: only 8 BPM.
        parts = [(120, EXERCISE), *cooling(150, 142), (60, resting(142))]
        self.assertEqual(alert_times(run(EmergencyDetector(), parts)), [180 + 30])

    def test_the_recovery_check_can_be_switched_off(self):
        config = DetectorConfig(check_recovery=False)
        results = run(EmergencyDetector(config), [(120, EXERCISE), (300, HIGH_AT_REST)])
        self.assertEqual(alert_times(results), [118 + 180 + 30])

    def test_rest_check_switch_off_always_uses_the_resting_range(self):
        config = DetectorConfig(persist_seconds=0, require_rest=False)
        results = run(EmergencyDetector(config), [(120, EXERCISE)])
        self.assertEqual(results[0][1].status, "alert")
        self.assertEqual(results[0][1].activity, "rest")


class ImOkQuietTimeTests(unittest.TestCase):
    """After "I'm OK": quiet for 10 minutes, unless the pulse goes 20 BPM further out."""

    def alerted_then_dismissed(self, hr):
        detector = EmergencyDetector()
        results = run(detector, [(40, resting(hr))])
        self.assertIn("alert", statuses(results))
        detector.dismiss()
        return detector

    def test_quiet_for_10_minutes_at_the_same_pulse(self):
        detector = self.alerted_then_dismissed(150)
        later = run(detector, [(590, resting(150))], offset=40)
        self.assertEqual({d.reason for _, d in later}, {"snoozed"})

    def test_less_than_20_bpm_further_stays_quiet(self):
        detector = self.alerted_then_dismissed(150)  # 30 BPM above 120
        later = run(detector, [(300, resting(169))], offset=40)  # 49 above: 19 further
        self.assertNotIn("alert", statuses(later))

    def test_20_bpm_further_out_asks_again_after_30_s(self):
        detector = self.alerted_then_dismissed(150)
        later = run(detector, [(60, resting(170))], offset=40)  # 50 above: 20 further
        self.assertEqual(alert_times(later), [40 + 30])

    def test_works_for_a_slow_pulse_too(self):
        detector = self.alerted_then_dismissed(35)  # 5 below 40
        self.assertNotIn("alert", statuses(run(detector, [(100, resting(30))], offset=40)))
        detector = self.alerted_then_dismissed(35)
        self.assertEqual(alert_times(run(detector, [(60, resting(15))], offset=40)), [70])

    def test_quiet_time_ends_after_10_minutes(self):
        detector = self.alerted_then_dismissed(150)
        later = run(detector, [(700, resting(150))], offset=40)
        # dismissed at t=38: quiet until 638, then 30 s to confirm
        self.assertEqual(alert_times(later), [638 + 30])

    def test_reset_after_a_help_request_has_no_quiet_time(self):
        detector = self.alerted_then_dismissed(150)
        detector.reset()  # what the simulator does when the case was not "I'm OK"
        self.assertEqual(alert_times(run(detector, [(60, resting(150))], offset=40)), [70])


if __name__ == "__main__":
    unittest.main()            