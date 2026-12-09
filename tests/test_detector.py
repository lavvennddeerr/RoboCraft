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

    def test_timer_starts_when_the_wrist_stops_not_when_exercise_started(self):
        results = run(EmergencyDetector(), [(120, EXERCISE), (60, HIGH_AT_REST)])
        alerts = [t for t, d in results if d.status == "alert"]
        self.assertEqual(alerts, [120 + 30])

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
        later = run(detector, [(600, HIGH_AT_REST)], offset=42)
        alerts = [t for t, d in later if d.status == "alert"]
        # quiet until 40 + 300 s, then a fresh 30 s of persistence is needed.
        self.assertEqual(len(alerts), 1)
        self.assertGreaterEqual(alerts[0], 38 + 300 + 30)
        self.assertEqual(
            {d.reason for t, d in later if t < 38 + 300}, {"snoozed"}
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
        results = run(detector, [(60, HIGH_AT_REST)])  # 150 BPM > 135 BPM
        alerts = [t for t, d in results if d.status == "alert"]
        self.assertEqual(alerts, [30])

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

if __name__ == "__main__":
    unittest.main()            