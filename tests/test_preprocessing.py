import unittest

import numpy as np

from data_processing.preprocessing import (
    VARIANTS,
    balance_weights,
    label_noise_mask,
    prepare_training,
)


def table(bpm, activity=None):
    bpm = np.asarray(bpm, dtype=float)
    activity = np.zeros(len(bpm), dtype=int) if activity is None else np.asarray(activity)
    return np.arange(len(bpm), dtype=float).reshape(-1, 1), bpm, activity


class LabelNoiseTests(unittest.TestCase):
    def test_single_spike_is_removed_and_neighbours_kept(self):
        bpm = np.full(20, 70.0)
        bpm[9] = 120.0
        keep = label_noise_mask(bpm)
        self.assertFalse(keep[9])
        self.assertEqual(int(keep.sum()), 19)

    def test_real_fast_change_is_kept(self):
        bpm = np.linspace(60, 120, 40)  # 1.5 BPM per window
        self.assertTrue(label_noise_mask(bpm).all())

    def test_errors_at_both_ends_are_removed(self):
        bpm = np.full(10, 70.0)
        bpm[0] = 130.0
        bpm[-1] = 20.0
        keep = label_noise_mask(bpm)
        self.assertFalse(keep[0])
        self.assertFalse(keep[-1])
        self.assertEqual(int(keep.sum()), 8)

    def test_lasting_change_is_not_an_error(self):
        bpm = np.array([70.0] * 15 + [85.0] * 15)  # real jump of 15 BPM that lasts
        self.assertTrue(label_noise_mask(bpm).all())

    def test_tiny_inputs(self):
        self.assertEqual(len(label_noise_mask([])), 0)
        self.assertTrue(label_noise_mask([70.0]).all())


class BalanceTests(unittest.TestCase):
    def test_rare_group_weighs_more_and_average_is_one(self):
        groups = np.array([0] * 90 + [1] * 10)
        weights = balance_weights(groups)
        self.assertAlmostEqual(float(weights.mean()), 1.0)
        self.assertGreater(weights[-1], weights[0] * 3)

    def test_weights_are_limited(self):
        groups = np.array([0] * 10_000 + [1])
        raw_ratio = 10_000  # without a limit the rare window would weigh 10000 times more
        weights = balance_weights(groups)
        self.assertLess(weights.max() / weights.min(), raw_ratio / 100)

    def test_equal_groups_get_equal_weights(self):
        weights = balance_weights(np.array([0, 1, 2, 3] * 5))
        np.testing.assert_allclose(weights, 1.0)


class PrepareTrainingTests(unittest.TestCase):
    def setUp(self):
        spike = np.full(20, 70.0)
        spike[5] = 130.0
        self.tables = {"A": table(spike), "B": table(np.full(20, 80.0))}

    def test_baseline_changes_nothing(self):
        X, y, weights = prepare_training(self.tables, ["A", "B"], **VARIANTS["baseline"])
        self.assertEqual(len(y), 40)
        self.assertIsNone(weights)

    def test_clean_removes_only_the_error(self):
        X, y, _ = prepare_training(self.tables, ["A", "B"], clean=True)
        self.assertEqual(len(y), 39)
        self.assertNotIn(130.0, y)

    def test_only_requested_participants_are_used(self):
        X, y, _ = prepare_training(self.tables, ["B"])
        self.assertTrue((y == 80.0).all())

    def test_all_variants_run_with_matching_lengths(self):
        for name, options in VARIANTS.items():
            with self.subTest(name):
                X, y, weights = prepare_training(self.tables, ["A", "B"], **options)
                self.assertEqual(len(X), len(y))
                if weights is not None:
                    self.assertEqual(len(weights), len(y))

    def test_unknown_balance_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_training(self.tables, ["A"], balance="speed")


if __name__ == "__main__":
    unittest.main()
