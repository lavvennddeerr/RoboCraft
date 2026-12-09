import math
import unittest

from data_processing.features import features_from_window
from data_processing.signal_quality import (
    Quality,
    QualityLimits,
    assess,
    inputs_from_features,
)
from data_processing.synthetic import make_window


def inputs(window):
    return inputs_from_features(features_from_window(window))


class AssessTests(unittest.TestCase):
    def test_clear_pulse_at_rest_is_reliable(self):
        self.assertEqual(assess(0.01, 0.5), Quality(True, True, "ok"))

    def test_clear_pulse_while_moving_is_reliable_but_not_at_rest(self):
        self.assertEqual(assess(0.4, 0.5), Quality(True, False, "ok"))

    def test_unclear_pulse_is_not_reliable(self):
        self.assertEqual(assess(0.01, 0.1), Quality(False, True, "no_clear_pulse"))

    def test_missing_numbers_are_not_reliable(self):
        for movement, concentration in [(math.nan, 0.5), (0.01, math.inf)]:
            with self.subTest(movement=movement, concentration=concentration):
                self.assertEqual(assess(movement, concentration).reason, "invalid_values")

    def test_limits_are_checked(self):
        with self.assertRaises(ValueError):
            QualityLimits(min_concentration=1.5)
        with self.assertRaises(ValueError):
            QualityLimits(rest_movement_g=0)

    def test_custom_limit_is_used(self):
        strict = QualityLimits(min_concentration=0.6)
        self.assertFalse(assess(0.01, 0.5, strict).reliable)


class GeneratedWindowTests(unittest.TestCase):
    """The default limits must separate a clear generated pulse from generated noise.

    The limit comes from real recordings (see signal_quality.py), so a few noise windows
    pass it. That is allowed for in the detector.
    """

    def test_generated_pulses_always_pass(self):
        for seed in range(60):
            with self.subTest(seed=seed):
                pulse = assess(*inputs(make_window(72, 0.01, seed=seed)))
                self.assertTrue(pulse.reliable and pulse.at_rest)

    def test_generated_noise_is_almost_always_rejected(self):
        rejected = [
            not assess(*inputs(make_window(0, 0.01, seed=seed))).reliable for seed in range(200)
        ]
        self.assertGreaterEqual(sum(rejected) / len(rejected), 0.90)

    def test_rejected_noise_is_reported_as_no_clear_pulse(self):
        results = [assess(*inputs(make_window(0, 0.01, seed=seed))) for seed in range(50)]
        self.assertEqual({r.reason for r in results if not r.reliable}, {"no_clear_pulse"})

    def test_exercise_window_is_not_at_rest(self):
        self.assertFalse(assess(*inputs(make_window(150, 0.6))).at_rest)

    def test_flat_signal_is_not_reliable(self):
        import numpy as np

        from data_processing.features import features

        movement, concentration = inputs_from_features(
            features(np.zeros(512), np.zeros((256, 3)))
        )
        self.assertFalse(assess(movement, concentration).reliable)


if __name__ == "__main__":
    unittest.main()
