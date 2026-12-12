import unittest

import numpy as np

from ai_agent.detector import DetectorConfig
from ai_agent.evaluate_detector import (
    MAX_REJECTED_AT_REST,
    activity_name,
    choose_limit,
    injected_delays,
    replay,
    with_limit,
)
from data_processing.features import FEATURE_NAMES
from data_processing.signal_quality import CONCENTRATION_INDEX, MOVEMENT_INDEX


def table(count, movement=0.01, clarity=0.5):
    X = np.zeros((count, len(FEATURE_NAMES)))
    X[:, MOVEMENT_INDEX] = movement
    X[:, CONCENTRATION_INDEX] = clarity
    return X


class ReplayTests(unittest.TestCase):
    """Windows are 2 s apart, so window number 15 is second 30."""

    def test_normal_pulse_gives_no_alert(self):
        self.assertEqual(replay(table(600), np.full(600, 72.0), DetectorConfig()), [])

    def test_fast_pulse_alerts_after_30_s_then_again_after_the_quiet_period(self):
        alerts = replay(table(600), np.full(600, 150.0), DetectorConfig())
        # 30 s to confirm, dismissed, 600 s (300 windows) quiet, then another 30 s to confirm.
        self.assertEqual(alerts, [15, 330])

    def test_without_checks_one_bad_estimate_alerts(self):
        estimates = np.full(100, 72.0)
        estimates[40] = 200.0
        none = DetectorConfig(persist_seconds=0, require_rest=False, require_quality=False)
        self.assertEqual(replay(table(100), estimates, none), [40])
        self.assertEqual(replay(table(100), estimates, DetectorConfig()), [])

    def test_exercise_is_ignored_when_rest_is_required(self):
        moving = table(300, movement=0.4)
        estimates = np.full(300, 150.0)
        self.assertEqual(replay(moving, estimates, DetectorConfig()), [])

    def test_unclear_signal_is_ignored_when_quality_is_required(self):
        noisy = table(300, clarity=0.05)
        estimates = np.full(300, 150.0)
        self.assertEqual(replay(noisy, estimates, DetectorConfig()), [])

    def test_with_limit_changes_only_the_clarity_limit(self):
        config = with_limit(DetectorConfig(), 0.15)
        self.assertEqual(config.limits.min_concentration, 0.15)
        self.assertEqual(config.limits.rest_movement_g, DetectorConfig().limits.rest_movement_g)
        self.assertEqual(config.persist_seconds, DetectorConfig().persist_seconds)

    def test_activity_names(self):
        self.assertEqual(activity_name(1), "1 sitting")
        self.assertEqual(activity_name(99), "99 ?")
        
    def test_custom_patient_profile_changes_replay_alerts(self):
        from ai_agent.models import PatientProfile

        profile = PatientProfile(label="high_baseline", rest_min_bpm=50.0, rest_max_bpm=155.0)
        # 150 BPM is within this patient's 50..155 BPM resting range, so no alert is raised.
        self.assertEqual(replay(table(120), np.full(120, 150.0), DetectorConfig(), profile=profile), [])

class ChooseLimitTests(unittest.TestCase):
    def test_picks_the_strictest_limit_inside_the_budget(self):
        shares = {0.0: 0.0, 0.1: 0.05, 0.2: MAX_REJECTED_AT_REST, 0.3: 0.6}
        self.assertEqual(choose_limit(shares), 0.2)

    def test_falls_back_to_no_check_when_nothing_fits(self):
        self.assertEqual(choose_limit({0.0: 0.5, 0.1: 0.9}), 0.0)


class InjectedDelayTests(unittest.TestCase):
    def tables(self, **kwargs):
        X = table(600, **kwargs)  # 1200 s of recording
        return {"S1": (X, np.zeros(600), np.zeros(600, dtype=int))}

    def test_clear_resting_signal_is_alerted_after_30_s(self):
        delays = injected_delays(self.tables(), {"S1": np.zeros(600)}, DetectorConfig(), ["S1"])
        self.assertGreater(len(delays), 5)
        self.assertEqual(set(delays), {30})

    def test_unreadable_signal_never_alerts(self):
        delays = injected_delays(
            self.tables(clarity=0.05), {"S1": np.zeros(600)}, DetectorConfig(), ["S1"]
        )
        self.assertGreater(len(delays), 5)
        self.assertEqual(set(delays), {None})

    def test_moving_wrist_gives_no_episodes(self):
        delays = injected_delays(
            self.tables(movement=0.4), {"S1": np.zeros(600)}, DetectorConfig(), ["S1"]
        )
        self.assertEqual(delays, [])


if __name__ == "__main__":
    unittest.main()
