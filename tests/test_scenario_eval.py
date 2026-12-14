"""The synthetic scenario evaluation (experiments/scenario_eval.py): its scenarios and harness."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

from ai_agent.llm import LLMConfig, TriageAssistant
from data_processing.hr_estimator import HeartRateEstimator

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("scenario_eval", ROOT / "experiments" / "scenario_eval.py")
scenario_eval = importlib.util.module_from_spec(SPEC)
sys.modules["scenario_eval"] = scenario_eval  # dataclasses look the module up here
SPEC.loader.exec_module(scenario_eval)  # importing changes nothing: the environment is set in main()


def offline():
    return TriageAssistant(LLMConfig(), lambda *_args: None)


def by_name(name):
    return next(s for s in scenario_eval.SCENARIOS if s.name == name)


class ScenarioDefinitionTests(unittest.TestCase):
    def test_every_requested_scenario_is_there_with_an_expected_result(self):
        names = {s.name: s.group for s in scenario_eval.SCENARIOS}
        for name, group in {
            "very_high_at_rest": "danger", "rapid_rise_at_rest": "danger",
            "weak_recovery_after_exercise": "danger", "very_low_direct_reading": "danger",
            "very_low_from_signal": "danger", "repeated_episodes": "danger",
            "no_answer_from_wearer": "danger", "slightly_high_at_rest": "borderline",
            "high_in_exercise_within_limits": "borderline", "rest": "normal", "walking": "normal",
            "exercise": "normal", "single_spike": "normal", "weak_signal": "normal",
        }.items():
            self.assertEqual(names.get(name), group, name)
        for scenario in scenario_eval.SCENARIOS:
            self.assertTrue(scenario.expect_note)
            self.assertEqual(scenario.expect_seconds is not None, scenario.expect_asked, scenario.name)
            self.assertLess(scenario.danger_from, sum(p.seconds for p in scenario.parts))

    def test_the_signal_miss_is_expected_and_said_so(self):
        scenario = by_name("very_low_from_signal")
        self.assertFalse(scenario.expect_asked)
        self.assertIn("MISSED", scenario.expect_note)

    def test_saved_results_say_they_are_synthetic(self):
        saved = json.loads((ROOT / "experiments" / "results" / "scenario_eval.json").read_text(encoding="utf-8"))
        self.assertIn("not a clinical", saved["summary"]["note"])
        self.assertEqual(len(saved["results"]), len(scenario_eval.SCENARIOS))
        markdown = (ROOT / "experiments" / "results" / "scenario_eval.md").read_text(encoding="utf-8")
        self.assertIn("not a clinical", markdown)


class HarnessTests(unittest.TestCase):
    """Without the LLM (fallback texts), so this stays fast; the real run uses the local model."""

    @classmethod
    def setUpClass(cls):
        cls.estimator = HeartRateEstimator()

    def test_normal_rest_is_never_asked(self):
        result = scenario_eval.run(by_name("rest"), self.estimator, offline())
        self.assertFalse(result["asked"])
        self.assertTrue(result["as_expected"])

    def test_a_direct_low_reading_runs_through_the_agent_without_waiting(self):
        result = scenario_eval.run(by_name("very_low_direct_reading"), self.estimator, offline())
        self.assertTrue(result["first_question_as_expected"])
        self.assertEqual(result["seconds_to_first_question"], 30)
        self.assertEqual(result["cases"][0]["outcome"], "hospital_called")  # dry run: nothing rang


if __name__ == "__main__":
    unittest.main()
