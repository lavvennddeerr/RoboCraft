"""The separate peak check for high pulses the model cannot output (above ~165 BPM)."""
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from ai_agent.detector import EmergencyDetector, reading_from_window
from data_processing import peak_check
from data_processing.hr_estimator import MODEL_PATH, HeartRateEstimator, window_heart_rate
from data_processing.synthetic import make_window

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


class StubEstimator:
    """Answers like the real model does outside its range: always the same normal number."""

    def __init__(self, bpm):
        self.bpm = bpm

    def estimate_features(self, _values):
        return self.bpm


def peak_of(window):
    acc = np.column_stack([window.acc_x, window.acc_y, window.acc_z])
    return peak_check.look(np.asarray(window.ppg), acc)


CLEAR_HIGH = peak_check.Peak(bpm=200.0, share=0.95, half_ratio=0.0, acc_bpm=150.0, movement_g=0.01)


class PeakCheckTests(unittest.TestCase):
    def test_clear_high_peak_is_used_from_170_to_230(self):
        for bpm in (170, 180, 200, 220, 230):
            for move in (0.01, 0.6):
                with self.subTest(bpm=bpm, move=move):
                    peak = peak_of(make_window(bpm, move, seed=3))
                    self.assertAlmostEqual(peak.bpm, bpm, delta=1.5)
                    self.assertAlmostEqual(peak_check.usable(peak), bpm, delta=1.5)

    def test_peak_is_found_but_not_used_below_the_high_edge(self):
        """Low pulses were measured as unsafe on PPG-DaLiA (often half the real pulse): not used."""
        for bpm in (30, 35, 45, 60, 80, 120, 160):
            with self.subTest(bpm=bpm):
                peak = peak_of(make_window(bpm, 0.01, seed=3))
                self.assertAlmostEqual(peak.bpm, bpm, delta=1.5)
                self.assertIsNone(peak_check.usable(peak))

    def test_inside_the_models_range_the_peak_is_not_used(self):
        for bpm in (60, 80, 120, 160):
            with self.subTest(bpm=bpm):
                self.assertIsNone(peak_check.usable(peak_of(make_window(bpm, 0.01, seed=3))))

    def test_unclear_signal_is_not_used(self):
        self.assertIsNone(peak_check.usable(replace(CLEAR_HIGH, share=peak_check.CLEAR_SHARE - 0.01)))
        self.assertIsNone(peak_check.usable(None))

    def test_second_harmonic_of_a_normal_pulse_is_not_used(self):
        self.assertIsNone(peak_check.usable(replace(CLEAR_HIGH, half_ratio=0.5)))

    def test_the_wrists_own_rhythm_is_not_used_while_moving(self):
        for acc_bpm in (200.0, 100.0):  # the movement itself, or its double
            with self.subTest(acc_bpm=acc_bpm):
                self.assertIsNone(peak_check.usable(replace(CLEAR_HIGH, acc_bpm=acc_bpm, movement_g=0.4)))
        # at rest the accelerometer's rhythm means nothing
        self.assertEqual(peak_check.usable(replace(CLEAR_HIGH, acc_bpm=200.0)), 200.0)

    def test_nothing_above_230_or_low(self):
        self.assertIsNone(peak_check.usable(replace(CLEAR_HIGH, bpm=240.0)))
        self.assertIsNone(peak_check.usable(replace(CLEAR_HIGH, bpm=35.0)))


class WindowHeartRateTests(unittest.TestCase):
    def test_low_pulse_keeps_the_model_a_known_limit(self):
        window = make_window(35, 0.01, seed=1)
        self.assertEqual(window_heart_rate(StubEstimator(71.0), window, None), 71.0)

    def test_high_pulse_reads_high(self):
        window = make_window(200, 0.6, seed=1)
        self.assertAlmostEqual(window_heart_rate(StubEstimator(170.0), window, None), 200, delta=1.5)

    def test_normal_pulse_keeps_the_model(self):
        window = make_window(80, 0.01, seed=1)
        self.assertEqual(window_heart_rate(StubEstimator(81.0), window, None), 81.0)

    def test_noise_keeps_the_model(self):
        window = make_window(0, 0.01, seed=1)
        self.assertEqual(window_heart_rate(StubEstimator(99.0), window, None), 99.0)

    def test_very_high_pulse_at_rest_is_asked_about(self):
        """200 BPM at rest goes through the signal and the detector: an alert, not 'normal'."""
        detector = EmergencyDetector()
        statuses = []
        for i in range(45):  # 90 s, one window every 2 s
            stamp = (START + timedelta(seconds=2 * i)).isoformat()
            reading = reading_from_window(make_window(200, 0.01, seed=i, timestamp=stamp), StubEstimator(71.0))
            statuses.append(detector.update(reading).status)
        self.assertIn("alert", statuses)


@unittest.skipUnless(MODEL_PATH.exists(), "the trained model is not here")
class RealModelTests(unittest.TestCase):
    def test_real_estimator_reads_normal_and_high_pulses(self):
        estimator = HeartRateEstimator()
        for bpm, move in ((55, 0.01), (75, 0.01), (130, 0.01), (180, 0.01), (200, 0.01), (200, 0.6), (220, 0.01)):
            with self.subTest(bpm=bpm, move=move):
                self.assertAlmostEqual(estimator.estimate(make_window(bpm, move, seed=2)), bpm, delta=6)


if __name__ == "__main__":
    unittest.main()
