import unittest

import numpy as np

from data_processing.personal_pulse import (
    BLOCKS,
    FEATURE_NAMES,
    GAP_FLOOR_BPM,
    MOVEMENT_FLOOR_G,
    PURGE_SECONDS,
    STEP_SECONDS,
    ActivityHistory,
    block_masks,
    history_features,
    thresholds,
)


class ActivityHistoryTests(unittest.TestCase):
    def test_inputs_use_only_movement_and_the_past(self):
        still = history_features(np.full(300, 0.01))
        self.assertEqual(still.shape, (300, len(FEATURE_NAMES)))
        self.assertAlmostEqual(still[-1, 0], MOVEMENT_FLOOR_G)  # below the floor counts as the floor
        self.assertEqual(still[-1, 4], 0.0)  # never moving in the last 5 min
        self.assertEqual(still[-1, 5], 10.0)  # capped at 10 minutes
        # The inputs at a moment never depend on what comes later.
        later = history_features(np.r_[np.full(150, 0.01), np.full(150, 0.6)])
        np.testing.assert_array_equal(still[:150], later[:150])

    def test_moving_then_resting_is_remembered_for_a_while(self):
        history = ActivityHistory()
        for _ in range(150):  # 5 minutes of exercise
            history.update(0.5)
        after = [history.update(0.01) for _ in range(60)]  # then 2 minutes still
        self.assertEqual(after[0][5], 0.0 + STEP_SECONDS / 60)
        self.assertGreater(after[-1][3], after[-1][1])  # the 10 min average remembers longer
        self.assertGreater(after[-1][4], 0.5)  # most of the last 5 minutes were moving
        history.reset()
        self.assertEqual(history.update(0.01)[4], 0.0)

    def test_a_missing_value_counts_as_still(self):
        self.assertEqual(ActivityHistory().update(float("nan"))[0], MOVEMENT_FLOOR_G)


class EvaluationTests(unittest.TestCase):
    def test_held_out_blocks_are_whole_time_blocks_with_a_gap(self):
        count = 4000
        masks = block_masks(count)
        self.assertEqual(len(masks), BLOCKS)
        covered = np.zeros(count, dtype=int)
        purge = int(PURGE_SECONDS / STEP_SECONDS)
        for train, test in masks:
            covered += test
            where = np.flatnonzero(test)
            self.assertEqual(where[-1] - where[0] + 1, len(where))  # one contiguous block
            self.assertFalse((train & test).any())
            near = np.zeros(count, dtype=bool)
            near[max(0, where[0] - purge) : where[-1] + purge + 1] = True
            self.assertFalse((train & near).any())  # nothing next to the block is trained on
        np.testing.assert_array_equal(covered, 1)  # every window is held out exactly once

    def test_thresholds_never_go_below_their_floors(self):
        quiet = thresholds(np.zeros(500))
        self.assertEqual((quiet["close_bpm"], quiet["gap_bpm"]), (5.0, GAP_FLOOR_BPM))
        noisy = thresholds(np.random.default_rng(0).normal(0, 15, 2000))
        self.assertGreater(noisy["gap_bpm"], GAP_FLOOR_BPM)
        self.assertEqual(thresholds(np.zeros(10))["basis_windows"], 10)


if __name__ == "__main__":
    unittest.main()
