"""The "Person" selector: a learned expected pulse (PPG-DaLiA subject) feeding the alert logic."""
import json
import re
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_agent.context import PERSONAL_KEYS, SYSTEM_GAP, SYSTEM_MILD, ContextFacts, judge_with_llm
from ai_agent.detector import DetectorConfig, EmergencyDetector, Reading
from ai_agent.llm import TriageAssistant
from ai_agent.models import AlertInfo
from ai_agent.personal import PersonalLimits, PersonalPulse
from data_processing.personal_pulse import METRICS_PATH, MODEL_PATH
from tests.test_context import Judge
from tests.test_detector import EXERCISE, HIGH_AT_REST, LOW_AT_REST, REST, START, alert_times

LIMITS = PersonalLimits(close_bpm=6.0, gap_bpm=20.0)


def run(detector, parts, step=2, offset=0):
    """parts: [(seconds, reading values, expected BPM or None)]. Returns [(t, Decision)]."""
    out, t = [], offset
    for seconds, values, expected in parts:
        for _ in range(0, seconds, step):
            reading = Reading(START + timedelta(seconds=t), expected_bpm=expected, **values)
            out.append((t, detector.update(reading)))
            t += step
    return out


def at(hr, movement=0.01):
    return {"hr_bpm": hr, "movement_g": movement, "concentration": 0.5}


def person(judge=None, config=DetectorConfig()):
    detector = EmergencyDetector(config, judge=judge)
    detector.set_personal(LIMITS)
    return detector


class DefaultIsUnchangedTests(unittest.TestCase):
    def test_without_a_person_the_expected_pulse_is_ignored(self):
        for parts, expected_alerts in (
            ([(240, at(105), 60.0)], []),  # inside the limits: never watched
            ([(240, at(130), 128.0)], [120]),  # mild: the usual 2 minutes
            ([(90, HIGH_AT_REST, 150.0)], [30]),
        ):
            with self.subTest(hr=parts[0][1]["hr_bpm"]):
                detector = EmergencyDetector()
                results = run(detector, parts)
                self.assertEqual(alert_times(results), expected_alerts)
                self.assertNotIn("expected_bpm", detector.facts.to_dict())

    def test_default_facts_and_prompts_are_exactly_as_before(self):
        facts = ContextFacts("still", 130.0, (40.0, 120.0), 10.0, "above", "not_in_recovery", None, 0.0,
                             "none", 0.0, 1)
        self.assertFalse(set(PERSONAL_KEYS) & set(facts.to_dict()))
        seen = []

        class Assistant:
            def ask_json(self, system, prompt):
                seen.append((system, json.loads(prompt)))
                return None

        judge_with_llm(facts, Assistant())
        self.assertEqual(seen[0][0], SYSTEM_MILD)


class GapWatchTests(unittest.TestCase):
    """Inside the limits but far above what this person's model expects: watched silently."""

    def test_a_large_gap_at_rest_is_watched_silently_then_asked_once(self):
        detector = person()
        results = run(detector, [(240, at(105), 70.0)])  # 35 over the expected pulse
        self.assertEqual(alert_times(results), [120])
        self.assertEqual({d.reason for t, d in results if t < 120}, {"watching_gap"})
        alert = next(d for t, d in results if d.status == "alert")
        self.assertEqual(alert.reason, "unexplained_gap")
        self.assertIn("expected for this person", detector.judgement.reason)
        facts = detector.judgement_facts.to_dict()
        self.assertEqual((facts["expected_bpm"], facts["gap_bpm"], facts["unexplained_gap"]), (70.0, 35.0, True))

    def test_back_near_the_expected_pulse_is_never_asked(self):
        results = run(person(judge=Judge("check_now")), [(60, at(105), 70.0), (200, at(75), 70.0)])
        self.assertEqual(alert_times(results), [])
        self.assertEqual(results[-1][1].reason, "within_range")

    def test_a_short_dip_does_not_restart_the_watch(self):
        parts = [(60, at(105), 70.0), (4, at(85), 70.0), (120, at(105), 70.0)]
        self.assertEqual(alert_times(run(person(), parts)), [120])

    def test_a_small_gap_is_not_watched(self):
        results = run(person(), [(240, at(85), 70.0)])  # 15 over: under this person's 20
        self.assertEqual(alert_times(results), [])
        self.assertEqual({d.reason for _, d in results}, {"within_range"})

    def test_not_while_moving_or_just_after_exercise(self):
        moving = {**EXERCISE, "hr_bpm": 150}
        results = run(person(), [(300, moving, 90.0)])  # 60 over expected, but moving
        self.assertEqual(alert_times(results), [])
        results = run(person(), [(120, moving, 140.0), (170, at(110), 70.0)])  # recovery: 3 min
        self.assertEqual(alert_times(results), [])
        self.assertNotIn("watching_gap", {d.reason for _, d in results})

    def test_getting_worse_during_the_gap_watch_is_asked_earlier(self):
        climbing = [(2, at(100 + 7 * i * 2 / 60), 70.0) for i in range(100)]  # 7 BPM a minute
        detector = person(judge=Judge("check_now", explained_by="worsening"))
        alerts = alert_times(run(detector, climbing))
        self.assertEqual(len(alerts), 1)
        self.assertLess(alerts[0], 120)
        self.assertEqual((detector.judgement.source, detector.judgement.explained_by), ("llm", "worsening"))
        steady = person(judge=Judge("check_now", explained_by="worsening"))
        self.assertEqual(alert_times(run(steady, [(240, at(105), 70.0)])), [120])  # no worsening: 120 s

    def test_the_judge_gets_the_gap_question(self):
        seen = []

        class Assistant:
            def ask_json(self, system, prompt):
                seen.append((system, json.loads(prompt)))
                return {"state": "still", "explained_by": "steady", "verdict": "watch_quietly", "reason": "x"}

        detector = person()
        run(detector, [(30, at(105), 70.0)])
        judgement = judge_with_llm(detector.facts, Assistant())
        self.assertEqual(judgement.source, "llm")
        self.assertEqual(seen[0][0], SYSTEM_GAP)
        self.assertEqual(seen[0][1]["gap_bpm"], 35.0)

    def test_i_am_ok_keeps_the_gap_watch_quiet_too(self):
        detector = person()
        run(detector, [(130, at(105), 70.0)])
        detector.dismiss()
        results = run(detector, [(300, at(105), 70.0)], offset=130)
        self.assertEqual(alert_times(results), [])


class FixedSafetyStaysTests(unittest.TestCase):
    def test_forced_cases_are_the_same_with_a_person(self):
        for parts, expected in (
            ([(90, HIGH_AT_REST, 150.0)], [30]),  # 30 over the limit, even if "expected"
            ([(90, LOW_AT_REST, 35.0)], [30]),
            ([(20, at(105), 70.0), (90, HIGH_AT_REST, 70.0)], [50]),  # leaves the limits
        ):
            with self.subTest(hr=parts[-1][1]["hr_bpm"]):
                self.assertEqual(alert_times(run(person(Judge("watch_quietly")), parts)), expected)

    def test_a_mild_pulse_close_to_expected_is_watched_longer(self):
        close = person()
        self.assertEqual(alert_times(run(close, [(300, at(130), 127.0)])), [240])
        far = person()
        self.assertEqual(alert_times(run(far, [(300, at(130), 70.0)])), [120])
        stops_being_close = person()
        parts = [(150, at(130), 127.0), (150, at(130), 100.0)]  # close, then the expectation drops
        self.assertEqual(alert_times(run(stops_being_close, parts)), [150])

    def test_the_longer_watch_is_a_setting(self):
        config = DetectorConfig(close_watch_seconds=180)
        self.assertEqual(alert_times(run(person(config=config), [(300, at(130), 127.0)])), [180])
        with self.assertRaises(ValueError):
            DetectorConfig(close_watch_seconds=-1)


@unittest.skipUnless(MODEL_PATH.exists(), "run python -m data_processing.personal_pulse first")
class LearnedModelTests(unittest.TestCase):
    def test_fifteen_people_and_default(self):
        pulse = PersonalPulse()
        self.assertEqual(pulse.names, [f"S{n}" for n in range(1, 16)])
        self.assertIsNone(pulse.update(0.01))  # Default: no expected pulse
        pulse.select("S1")
        self.assertTrue(30 < pulse.update(0.01) < 200)
        pulse.select("default")
        self.assertIsNone(pulse.update(0.01))
        for bad in ("S16", "s1", "Huda", 3):
            with self.assertRaises(ValueError):
                pulse.select(bad)

    def test_a_personal_model_is_used_only_where_it_won(self):
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        pulse = PersonalPulse()
        for name, row in metrics["per_subject"].items():
            won = row["held_out_mae_bpm"]["personal"] < row["held_out_mae_bpm"]["general"]
            self.assertEqual(row["uses"], "personal" if won else "general")
            self.assertEqual(pulse._people[name]["kind"], row["uses"])
            self.assertGreaterEqual(row["gap_bpm"], 20.0)

    def test_no_subject_details_are_saved(self):
        text = METRICS_PATH.read_text(encoding="utf-8").casefold()
        for detail in ("age", "weight", "height", "gender", "sex", "skin"):
            self.assertIsNone(re.search(rf"\b{detail}\b", text), detail)
        for name, entry in PersonalPulse()._people.items():
            self.assertRegex(name, r"^S\d{1,2}$")
            self.assertLessEqual(set(entry), {"general", "personal", "kind", "close_bpm", "gap_bpm", "basis_windows"})

    def test_the_page_summary_shows_expected_and_actual(self):
        pulse = PersonalPulse()
        self.assertIsNone(pulse.summary(72.0)["selected"])
        pulse.select("S5")
        pulse.update(0.01)
        chosen = pulse.summary(110.0)["selected"]
        self.assertEqual(chosen["id"], "S5")
        self.assertAlmostEqual(chosen["gap_bpm"], round(110.0 - chosen["expected_bpm"], 1), delta=0.11)
        self.assertGreater(chosen["resting_expected_bpm"], 80)  # S5's pulse at rest is high


class AlertWordingTests(unittest.TestCase):
    ALERT = AlertInfo(datetime(2026, 12, 14, tzinfo=timezone.utc), 105.0, 120.0, reason="unexplained_gap",
                      safe_range=(40.0, 120.0), expected_bpm=70.0)

    def test_a_gap_alert_says_inside_the_limits(self):
        text = self.ALERT.describe()
        self.assertIn("inside the limits", text)
        self.assertIn("35 BPM above the 70 BPM expected", text)
        self.assertNotIn("outside", text)
        self.assertIn("expected for this person", TriageAssistant._alert_facts(self.ALERT))

    def test_the_model_may_not_call_it_outside_the_range(self):
        side = TriageAssistant._alert_labels(self.ALERT)["pulse"]
        self.assertTrue(side.startswith("inside"))
        for wrong in ("The pulse stayed above the safe range.", "It is outside the limits."):
            self.assertIsNotNone(TriageAssistant._wording_problem(wrong, side))
        self.assertIsNone(TriageAssistant._wording_problem("The pulse was higher than expected at rest.", side))


class SimulatorTests(unittest.TestCase):
    def test_the_selector_and_a_gap_alert_in_the_simulator(self):
        from ai_agent.llm import LLMConfig
        from ai_agent.settings import Settings
        from ai_agent.simulator import SimulatorRuntime
        from ai_agent.tools import DryRunCaller, DryRunSmsSender
        from data_processing.hr_estimator import HeartRateEstimator
        from data_processing.synthetic import make_window
        from tests.test_simulator import FixedFinder

        if not MODEL_PATH.exists():
            self.skipTest("no learned models")
        with tempfile.TemporaryDirectory() as folder:
            runtime = SimulatorRuntime(
                settings=Settings(countdown_seconds=300), estimator=HeartRateEstimator(), finder=FixedFinder(),
                sms=DryRunSmsSender(), caller=DryRunCaller(), log_path=Path(folder) / "cases.jsonl",
                assistant=TriageAssistant(LLMConfig()),
            )
            self.assertIsNone(runtime.snapshot()["person"]["selected"])
            with self.assertRaises(ValueError):
                runtime.select_person("S99")
            runtime.select_person("S1")
            start, snapshot = datetime.now(timezone.utc), None
            for i in range(80):
                window = make_window(105, 0.01, seed=i, timestamp=(start + timedelta(seconds=2 * i)).isoformat())
                snapshot = runtime.process_window(window)
                if snapshot["phase"] in ("wearer_check", "processing"):
                    break
            self.assertEqual(snapshot["phase"], "wearer_check")
            self.assertEqual(runtime._alert_info.reason, "unexplained_gap")
            self.assertIsNotNone(runtime._alert_info.expected_bpm)
            self.assertIn("watching_gap", [e["event"] for e in snapshot["context"]["quiet_log"]])
            selected = snapshot["person"]["selected"]
            self.assertEqual(selected["id"], "S1")
            self.assertGreater(selected["gap_bpm"], 20)


if __name__ == "__main__":
    unittest.main()
