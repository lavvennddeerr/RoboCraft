import unittest

from ai_agent.calibration import AutoBaselineLearner


class AutoBaselineLearnerTests(unittest.TestCase):
    def test_stable_resting_samples_converge_and_build_profile(self):
        learner = AutoBaselineLearner()
        for reading in (70, 71, 70, 70, 71, 70):
            status = learner.feed(reading)

        self.assertTrue(status["converged"])
        self.assertAlmostEqual(status["profile"].rest_min_bpm, 58.3, places=1)
        self.assertAlmostEqual(status["profile"].rest_max_bpm, 82.3, places=1)

    def test_profile_bounds_are_valid_for_mean_at_supported_limits(self):
        for reading in (40, 120):
            learner = AutoBaselineLearner()
            learner.feed(reading)
            profile = learner.build_profile()
            self.assertLess(profile.rest_min_bpm, profile.rest_max_bpm)

    def test_profile_rejects_mean_outside_supported_limits(self):
        learner = AutoBaselineLearner()
        with self.assertRaisesRegex(ValueError, "hr_bpm"):
            learner.feed(20)

    def test_never_learns_a_resting_rate_outside_40_to_120(self):
        for reading in (39.9, 120.1, 150):
            with self.subTest(reading=reading):
                learner = AutoBaselineLearner()
                with self.assertRaisesRegex(ValueError, "between 40.0 and 120.0"):
                    learner.feed(reading)
                self.assertEqual(learner.samples, [])

    def test_learned_range_stays_inside_40_to_120(self):
        for readings in ((115, 116, 115, 115, 116, 115), (45, 44, 45, 45, 44, 45)):
            with self.subTest(readings=readings):
                learner = AutoBaselineLearner()
                for reading in readings:
                    status = learner.feed(reading)
                profile = status["profile"]
                self.assertGreaterEqual(profile.rest_min_bpm, 40.0)
                self.assertLessEqual(profile.rest_max_bpm, 120.0)

    def test_invalid_convergence_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "stable_steps_required"):
            AutoBaselineLearner(stable_steps_required=0)


if __name__ == "__main__":
    unittest.main()
