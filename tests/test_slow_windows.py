"""Windows that arrive slowly (a browser tab in the background sends about one a minute).

A pulse that stays high must still be asked about and count as ONE episode, with the same limits
and timings as with a window every 2 s. Before the fix, every slow window started a new episode
and restarted the timer, so the wearer was never asked.
"""
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_agent.detector import DetectorConfig, EmergencyDetector, Reading
from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.settings import Settings
from ai_agent.simulator import SimulatorRuntime
from ai_agent.tools import DryRunCaller, DryRunSmsSender
from data_processing.hr_estimator import HeartRateEstimator
from data_processing.synthetic import make_window

START = datetime(2026, 12, 14, 11, 0, tzinfo=timezone.utc)


def run(step_seconds, bpm, minutes=10, detector=None):
    """Feed a steady pulse at rest every step_seconds. Returns (seconds when asked or None,
    the alert decision, episodes in the last hour)."""
    detector = detector or EmergencyDetector(DetectorConfig())
    decision = None
    for i in range(int(minutes * 60 / step_seconds) + 1):
        time = START + timedelta(seconds=i * step_seconds)
        decision = detector.update(Reading(time, bpm, 0.01, 1.0))
        if decision.status == "alert":
            return i * step_seconds, decision, detector.context.episodes(time)
    return None, decision, detector.context.episodes(time)


class SlowWindowTests(unittest.TestCase):
    def test_a_little_high_every_2_s_is_asked_at_120_s_as_one_episode(self):
        asked, decision, episodes = run(2, 129)
        self.assertEqual(asked, 120)
        self.assertEqual(decision.reason, "persistent_abnormal_hr")
        self.assertEqual(episodes, 1)

    def test_a_little_high_every_60_s_is_still_asked_at_120_s_as_one_episode(self):
        asked, decision, episodes = run(60, 129)
        self.assertEqual(asked, 120)
        self.assertEqual(decision.reason, "persistent_abnormal_hr")
        self.assertEqual(episodes, 1)

    def test_far_outside_every_2_s_is_asked_at_30_s(self):
        asked, _, episodes = run(2, 165)
        self.assertEqual(asked, 30)
        self.assertEqual(episodes, 1)

    def test_far_outside_every_60_s_is_asked_at_the_first_window_after_30_s(self):
        asked, _, episodes = run(60, 165)
        self.assertEqual(asked, 60)
        self.assertEqual(episodes, 1)

    def test_a_reading_after_a_long_silence_starts_a_new_stretch(self):
        detector = EmergencyDetector(DetectorConfig())
        detector.update(Reading(START, 165, 0.01, 1.0))
        later = START + timedelta(seconds=DetectorConfig().slow_window_seconds + 30)
        decision = detector.update(Reading(later, 165, 0.01, 1.0))
        self.assertEqual(decision.status, "watching")  # not asked at once on one late reading
        self.assertEqual(decision.seconds_abnormal, 0)
        self.assertEqual(detector.context.episodes(later), 2)

    def test_a_normal_window_in_between_still_ends_the_episode(self):
        detector = EmergencyDetector(DetectorConfig())
        for i, bpm in enumerate((129, 129, 72, 129)):
            decision = detector.update(Reading(START + timedelta(seconds=60 * i), bpm, 0.01, 1.0))
        self.assertEqual(decision.status, "watching")
        self.assertEqual(decision.seconds_abnormal, 0)
        self.assertEqual(detector.context.episodes(START + timedelta(seconds=180)), 2)

    def test_the_simulator_asks_with_a_window_every_60_s(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = SimulatorRuntime(
                settings=Settings(countdown_seconds=300), estimator=HeartRateEstimator(),
                finder=None, sms=DryRunSmsSender(), caller=DryRunCaller(),
                log_path=Path(folder) / "cases.jsonl", assistant=TriageAssistant(LLMConfig()),
            )
            start = datetime.now(timezone.utc) - timedelta(minutes=10)
            phases = []
            for i in range(4):
                stamp = (start + timedelta(seconds=60 * i)).isoformat()
                phases.append(runtime.process_window(make_window(130, 0.01, seed=i, timestamp=stamp))["phase"])
                if phases[-1] in ("processing", "wearer_check"):
                    break
            self.assertEqual(phases[:2], ["watching", "watching"])
            self.assertIn(phases[2], ("processing", "wearer_check"))  # asked at 120 s
            self.assertEqual(runtime.detector.context.episodes(start + timedelta(seconds=120)), 1)


if __name__ == "__main__":
    unittest.main()
