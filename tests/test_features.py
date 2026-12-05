import unittest

import numpy as np

from data_processing.features import (
    FEATURE_NAMES,
    PPG_FEATURES,
    features,
    features_from_window,
)
from data_processing.synthetic import SCENARIOS, make_window


class FeatureTests(unittest.TestCase):
    def test_every_scenario_gives_finite_numbers(self):
        for name, settings in SCENARIOS.items():
            with self.subTest(name):
                values = features_from_window(make_window(**settings))
                self.assertEqual(len(values), len(FEATURE_NAMES))
                self.assertTrue(np.isfinite(values).all())

    def test_strongest_peak_matches_generated_pulse(self):
        for bpm in (60, 72, 110, 150):
            with self.subTest(bpm=bpm):
                values = features_from_window(make_window(bpm, 0.01))
                self.assertAlmostEqual(values[0], bpm, delta=2)

    def test_flat_signal_does_not_crash(self):
        values = features(np.zeros(512), np.zeros((256, 3)))
        self.assertTrue(np.isfinite(values).all())

    def test_ppg_only_features_ignore_movement(self):
        ppg = np.sin(np.linspace(0, 60, 512))
        still = np.tile([0.0, 0.0, 1.0], (256, 1))
        moving = still + np.sin(np.linspace(0, 120, 256))[:, None]
        count = len(PPG_FEATURES)
        np.testing.assert_array_equal(
            features(ppg, still)[:count], features(ppg, moving)[:count]
        )

    def test_signal_scale_does_not_matter(self):
        window = make_window(80, 0.1)
        acc = np.column_stack([window.acc_x, window.acc_y, window.acc_z])
        ppg = np.array(window.ppg)
        np.testing.assert_allclose(features(ppg, acc), features(ppg * 500, acc))


if __name__ == "__main__":
    unittest.main()
