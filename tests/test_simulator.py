import json
import tempfile
import threading
import time
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

from ai_agent.detector import DetectorConfig, EmergencyDetector
from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.models import Hospital, Location
from ai_agent.settings import Settings
from ai_agent.simulator import SimulatorRuntime, build_handler
from ai_agent.tools import DryRunCaller, DryRunSmsSender
from data_processing.hr_estimator import HeartRateEstimator
from data_processing.synthetic import make_window


class FixedFinder:
    def __init__(self):
        self.hospital = Hospital("Test Hospital", 32.56, 35.85, 1.0, emergency=True)
        self.locations = []

    def find(self, location, limit=5):
        self.locations.append(location)
        return [self.hospital][:limit]


class SimulatorRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimator = HeartRateEstimator()

    def make_runtime(self, temporary_directory, persist_seconds=2):
        caller = DryRunCaller()
        finder = FixedFinder()
        runtime = SimulatorRuntime(
            settings=Settings(countdown_seconds=5, approval_seconds=5),
            estimator=self.estimator,
            finder=finder,
            sms=DryRunSmsSender(),
            caller=caller,
            detector=EmergencyDetector(
                DetectorConfig(persist_seconds=persist_seconds)
            ),
            log_path=Path(temporary_directory) / "cases.jsonl",
        )
        return runtime, caller, finder

    @staticmethod
    def wait_for(runtime, phase):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            snapshot = runtime.snapshot()
            if snapshot["phase"] == phase:
                return snapshot
            time.sleep(0.01)
        raise AssertionError(f"agent did not reach phase {phase!r}: {runtime.snapshot()}")

    def send_high_windows(self, runtime, location=None):
        start = datetime.now(timezone.utc)
        for index in range(2):
            window = make_window(
                150,
                0.01,
                seed=index,
                timestamp=(start + timedelta(seconds=index * 2)).isoformat(),
            )
            snapshot = runtime.process_window(window, location)
        return snapshot

    def test_real_detector_gates_high_heart_rate_during_exercise(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _, _ = self.make_runtime(folder, persist_seconds=0)
            result = runtime.process_window(
                make_window(150, 0.6, seed=4, timestamp=datetime.now(timezone.utc).isoformat())
            )

        self.assertEqual(result["detector_status"], "normal")
        self.assertEqual(result["reason"], "moving")
        self.assertEqual(result["phase"], "normal")

    def test_agent_waits_for_wearer_then_explicit_hospital_approval(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, caller, finder = self.make_runtime(folder)
            live_location = Location(31.95, 35.91, "browser_gps")
            self.send_high_windows(runtime, live_location)
            self.wait_for(runtime, "wearer_check")
            runtime.respond_wearer("need_help")
            approval = self.wait_for(runtime, "approval")
            self.assertEqual(approval["hospitals"][0]["name"], "Test Hospital")
            self.assertEqual(finder.locations, [live_location])
            self.assertEqual(caller.calls, [])

            runtime.respond_approval(True, 0)
            result = self.wait_for(runtime, "complete")

            self.assertEqual(result["result"]["outcome"], "hospital_called")
            self.assertEqual(len(caller.calls), 1)
            self.assertIn("DRY RUN", result["result"]["plan"][-1]["detail"])
            self.assertTrue(Path(folder, "cases.jsonl").exists())
            later_window = make_window(
                150, 0.01, seed=3, timestamp=datetime.now(timezone.utc).isoformat()
            )
            self.assertEqual(runtime.process_window(later_window)["phase"], "complete")

    def test_patient_mode_learns_profile_from_simulated_rest_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _, _ = self.make_runtime(folder)
            runtime.select_mode("patient")
            start = datetime.now(timezone.utc)
            for index in range(6):
                runtime.process_window(
                    make_window(
                        74,
                        0.01,
                        seed=4,
                        timestamp=(start + timedelta(seconds=index * 2)).isoformat(),
                    )
                )
            snapshot = runtime.snapshot()

        self.assertTrue(snapshot["calibration"]["converged"])
        self.assertIsNotNone(snapshot["profile"])
        self.assertEqual(runtime.detector.active_range(), (
            snapshot["profile"]["rest_min_bpm"],
            snapshot["profile"]["rest_max_bpm"],
        ))

    def feed(self, runtime, bpm, movement, count, start, step=2):
        snapshot = None
        for index in range(count):
            snapshot = runtime.process_window(
                make_window(
                    bpm, movement, seed=index,
                    timestamp=(start + timedelta(seconds=index * step)).isoformat(),
                )
            )
        return snapshot

    def test_calibration_keeps_detecting_and_never_learns_a_dangerous_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _, _ = self.make_runtime(folder)
            runtime.select_mode("patient")
            self.feed(runtime, 150, 0.01, 2, datetime.now(timezone.utc))
            snapshot = self.wait_for(runtime, "wearer_check")
            calibration = snapshot["calibration"]
        self.assertEqual(calibration["count"], 0)  # 150 BPM at rest was not learned
        self.assertGreater(calibration["skipped"], 0)
        self.assertFalse(calibration["converged"])
        self.assertIsNone(snapshot["profile"])

    def test_calibration_does_not_learn_from_exercise_or_the_recovery_after_it(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _, _ = self.make_runtime(folder)
            runtime.select_mode("patient")
            start = datetime.now(timezone.utc)
            during = self.feed(runtime, 74, 0.6, 40, start)  # 80 s of exercise
            after = self.feed(runtime, 74, 0.01, 10, start + timedelta(seconds=82))  # recovery
        self.assertEqual(during["phase"], "calibrating")
        self.assertEqual(during["calibration"]["count"], 0)
        self.assertEqual(after["phase"], "calibrating")
        self.assertEqual(after["calibration"]["count"], 0)

    def test_an_exercise_alert_carries_the_exercise_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _, _ = self.make_runtime(folder)
            runtime.detector.config = DetectorConfig(
                persist_seconds=2, exercise_low_hr_bpm=50, exercise_high_hr_bpm=90
            )
            self.feed(runtime, 140, 0.6, 3, datetime.now(timezone.utc))
            self.wait_for(runtime, "wearer_check")
            alert = runtime._alert_info
        self.assertEqual(alert.activity, "exercise")
        self.assertEqual(alert.safe_range, (50, 90))
        self.assertIn("during exercise", alert.describe())

    def test_watch_page_shows_goal_plan_and_who_decided_without_personal_data(self):
        from ai_agent.models import Contact
        from ai_agent.planner import FIXED_ORDER, GOAL

        with tempfile.TemporaryDirectory() as folder:
            runtime, _, _ = self.make_runtime(folder)
            runtime.settings = Settings(
                countdown_seconds=5, approval_seconds=5, wearer_name="Huda",
                contacts=(Contact("Mother", "+962790000001"),),
            )
            self.assertIsNone(runtime.snapshot()["agent"])
            self.send_high_windows(runtime, Location(31.9539, 35.9106, "browser_gps"))
            self.wait_for(runtime, "wearer_check")
            runtime.respond_wearer("need_help")
            during = self.wait_for(runtime, "approval")["agent"]
            self.assertEqual(during["goal"], GOAL)
            self.assertEqual(during["planner"], "fixed")
            self.assertEqual(during["proposed_plan"], list(FIXED_ORDER))
            self.assertEqual(during["decisions"][-1]["action"], "request_approval")

            runtime.respond_approval(True, 0)
            after = self.wait_for(runtime, "complete")["agent"]
            self.assertEqual(
                [d["action"] for d in after["decisions"]], list(FIXED_ORDER) + ["stop"]
            )
            for decision in after["decisions"]:
                self.assertEqual(set(decision), {"action", "source", "reason"})
                self.assertIn(decision["source"], ("fixed", "rules"))
                self.assertTrue(decision["reason"])
            shown = json.dumps(after, ensure_ascii=False)
            for private in ("Huda", "Mother", "+9627", "0790", "31.95", "35.91", "Test Hospital"):
                self.assertNotIn(private, shown)

            runtime.clear_case()
            self.assertIsNone(runtime.snapshot()["agent"])

    def test_watch_page_draws_the_agent_panel_as_plain_text(self):
        script = Path(__file__).resolve().parents[1] / "smartwatch_simulator" / "script.js"
        source = script.read_text(encoding="utf-8")
        start = source.index("function renderAgentPanel")
        body = source[start:source.index("\nfunction ", start + 1)]
        self.assertIn("textContent", body)
        self.assertIn('rules: { label: "قواعد الكود"', source)
        self.assertNotIn("innerHTML", body)

    def test_local_api_exposes_state_and_mode_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _, _ = self.make_runtime(folder)
            server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(runtime))
            server.daemon_threads = True
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(f"{base_url}/api/state") as response:
                    initial = json.loads(response.read())
                payload = json.loads(
                    make_window(74, 0.01, seed=3).to_json()
                )
                payload["location"] = {
                    "lat": 31.95,
                    "lon": 35.91,
                    "source": "browser_gps",
                }
                window_request = urllib.request.Request(
                    f"{base_url}/api/window",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(window_request) as response:
                    updated = json.loads(response.read())
                request = urllib.request.Request(
                    f"{base_url}/api/mode",
                    data=json.dumps({"mode": "patient"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request) as response:
                    changed = json.loads(response.read())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

        self.assertEqual(initial["mode"], "normal")
        self.assertEqual(updated["location"]["source"], "browser_gps")
        self.assertEqual(updated["location"]["lat"], 31.95)
        self.assertEqual(changed["phase"], "calibrating")


class ContextAssistant:
    """Stands in for the local model when it reads the situation: always the same verdict."""

    enabled = True

    def __init__(self, verdict="watch_quietly"):
        self.verdict = verdict
        self.prompts = []

    def ask_json(self, system, prompt):
        self.prompts.append(prompt)
        facts = json.loads(prompt)
        if "getting worse" in system:  # the silent-watch question (a little over, at rest)
            explained = "worsening" if self.verdict == "check_now" else "steady"
            return {"state": facts["state"], "explained_by": explained, "verdict": self.verdict, "reason": "test"}
        explained = (
            "light_movement" if facts["state"] == "light_movement"
            else "signal_doubt" if facts["signal_doubt"] != "none" else "nothing"
        )
        return {"state": facts["state"], "explained_by": explained, "verdict": self.verdict, "reason": "test"}

    def status(self):
        return {"enabled": True, "provider": "test", "mode": "local model", "warning": None}


class ContextScenarioTests(unittest.TestCase):
    """One run per scenario button for the facts the LLM reads (generated windows, 2 s apart)."""

    @classmethod
    def setUpClass(cls):
        cls.estimator = HeartRateEstimator()

    def runtime(self, folder, assistant=None):
        return SimulatorRuntime(
            settings=Settings(countdown_seconds=300, approval_seconds=5),
            estimator=self.estimator, finder=FixedFinder(), sms=DryRunSmsSender(),
            caller=DryRunCaller(), log_path=Path(folder) / "cases.jsonl",
            assistant=assistant or ContextAssistant(),
        )

    def play(self, steps, assistant=None, limit=300):
        """steps: [(seconds, bpm, movement_g)]; bpm 0 = no pulse. Returns (check time, snapshot)."""
        with tempfile.TemporaryDirectory() as folder:
            runtime = self.runtime(folder, assistant)
            start, t, seed = datetime.now(timezone.utc), 0, 0
            for seconds, bpm, movement in steps:
                for _ in range(0, seconds, 2):
                    bpm_now = bpm(t) if callable(bpm) else bpm
                    window = make_window(bpm_now, movement, seed=seed, timestamp=(start + timedelta(seconds=t)).isoformat())
                    snapshot = runtime.process_window(window)
                    if snapshot["phase"] in ("wearer_check", "processing"):
                        return t, snapshot, runtime
                    time.sleep(0.003)  # let the background judge answer
                    t, seed = t + 2, seed + 1
                    if t > limit:
                        return None, snapshot, runtime
            return None, snapshot, runtime

    def test_a_little_over_at_rest_is_watched_silently_for_2_minutes_then_asked_once(self):
        checked, snapshot, runtime = self.play([(20, 72, 0.01), (180, 130, 0.07)])
        facts, judgement = snapshot["context"]["facts"], snapshot["context"]["judgement"]
        self.assertEqual(facts["state"], "light_movement")
        self.assertIsNone(facts["rising_bpm_per_min"])  # light movement: not "rising while still"
        self.assertEqual((judgement["verdict"], judgement["source"]), ("check_now", "code rule"))
        self.assertIn("silent watching", judgement["reason"])
        self.assertGreaterEqual(checked, 20 + 116)  # 120 s from the first reading over the limit
        self.assertLessEqual(checked, 20 + 130)
        self.assertEqual(runtime.sms.sent, [])  # only the wearer is asked at this point

    # The demo button "light movement, pulse settles by itself": over the limit for about 40 s.
    SETTLE = [(20, 72, 0.07), (40, 130, 0.07), (60, 85, 0.07)]

    def test_a_pulse_that_settles_during_the_quiet_window_is_never_checked(self):
        checked, snapshot, runtime = self.play(self.SETTLE)
        self.assertIsNone(checked)  # the wearer was never asked
        self.assertEqual(snapshot["phase"], "normal")
        self.assertEqual(snapshot["context"]["facts"]["outside_by_bpm"], 0)  # it settled
        used = snapshot["context"]["judgement_facts"]
        self.assertEqual(used["state"], "light_movement")
        self.assertEqual(snapshot["context"]["judgement"]["verdict"], "watch_quietly")
        self.assertEqual(runtime.sms.sent, [])  # no contact was alerted

    def test_a_model_that_says_check_now_without_worsening_does_not_ask(self):
        checked, snapshot, _ = self.play(self.SETTLE, ContextAssistant("check_now"))
        self.assertIsNone(checked)
        self.assertEqual(snapshot["phase"], "normal")

    def test_the_settle_demo_without_the_model_is_never_checked(self):
        checked, snapshot, _ = self.play(self.SETTLE, TriageAssistant(LLMConfig()))
        self.assertIsNone(checked)
        self.assertEqual(snapshot["phase"], "normal")

    def test_without_the_model_the_check_comes_after_the_silent_watch(self):
        checked, snapshot, runtime = self.play([(20, 72, 0.01), (180, 130, 0.07)], TriageAssistant(LLMConfig()))
        self.assertIsNone(runtime.detector.judge)
        self.assertEqual(snapshot["context"]["judge"], "code")
        self.assertGreaterEqual(checked, 20 + 116)
        self.assertLessEqual(checked, 20 + 130)

    # Still, a little over and slowly climbing (7 BPM a minute: below the forced 10).
    CLIMBING = [(240, lambda t: 115 + 7 * t / 60, 0.01)]  # with noise: over 120 from about 25 s

    def test_getting_worse_during_the_silent_watch_is_asked_earlier(self):
        checked, snapshot, _ = self.play(self.CLIMBING, ContextAssistant("check_now"))
        judgement = snapshot["context"]["judgement"]
        self.assertEqual((judgement["verdict"], judgement["source"], judgement["explained_by"]),
                         ("check_now", "llm", "worsening"))
        self.assertIn("getting worse", judgement["reason"])
        self.assertLess(snapshot["context"]["facts"]["seconds_outside"], 100)  # long before 120 s
        self.assertLess(checked, 120)

    def test_climbing_without_the_model_waits_for_the_end_of_the_watch(self):
        checked, snapshot, _ = self.play(self.CLIMBING, TriageAssistant(LLMConfig()))
        self.assertGreaterEqual(snapshot["context"]["facts"]["seconds_outside"], 120)
        self.assertGreaterEqual(checked, 120)
        self.assertIn("silent watching", snapshot["context"]["judgement"]["reason"])

    def test_normal_recovery_after_exercise_is_never_checked(self):
        cooling = lambda t: max(75, 150 - (t - 60) * 1.2)  # noqa: E731 - drops ~70 BPM in a minute
        checked, snapshot, _ = self.play([(60, 150, 0.6), (120, cooling, 0.01)])
        self.assertIsNone(checked)
        self.assertEqual(snapshot["context"]["facts"]["recovery"], "coming_down")

    def test_a_pulse_that_stays_high_after_exercise_is_checked_by_code(self):
        checked, snapshot, _ = self.play([(60, 150, 0.6), (200, 150, 0.01)])
        judgement = snapshot["context"]["judgement"]
        self.assertEqual((judgement["verdict"], judgement["source"]), ("check_now", "code rule"))
        self.assertIn("not coming down", judgement["reason"])
        self.assertLessEqual(checked, 60 + 60 + 40)

    def test_a_pulse_rising_fast_at_rest_is_checked_by_code(self):
        rising = lambda t: 100 + 22 * t / 60  # noqa: E731
        checked, snapshot, _ = self.play([(200, rising, 0.01)])
        self.assertIn("rising fast", snapshot["context"]["judgement"]["reason"])
        first_abnormal = (120 - 100) * 60 / 22
        self.assertLessEqual(checked, first_abnormal + 40)

    def test_a_loose_strap_gives_signal_doubt(self):
        steps = [(20, 72, 0.01)] + [(4, 130, 0.01), (2, 0, 0.01)] * 40
        checked, snapshot, _ = self.play(steps)
        self.assertIn(snapshot["context"]["facts"]["signal_doubt"], ("some", "high"))
        self.assertIsNotNone(checked)  # asked once, at the end of the silent watch
        self.assertIn("silent watching", snapshot["context"]["judgement"]["reason"])

    def test_repeated_episodes_are_checked_by_code(self):
        spikes = [(10, 130, 0.01), (26, 72, 0.01)] * 3
        checked, snapshot, _ = self.play([(20, 72, 0.01), *spikes, (60, 130, 0.01)])
        self.assertGreaterEqual(snapshot["context"]["facts"]["episodes_last_hour"], 3)
        self.assertEqual(snapshot["context"]["judgement"]["source"], "code rule")
        self.assertIsNotNone(checked)

    def test_the_model_never_sees_personal_data(self):
        assistant = ContextAssistant()
        with tempfile.TemporaryDirectory() as folder:
            runtime = self.runtime(folder, assistant)
            runtime.settings = Settings(countdown_seconds=300, wearer_name="Huda")
            start = datetime.now(timezone.utc)
            for i in range(30):
                runtime.process_window(
                    make_window(130, 0.07, seed=i, timestamp=(start + timedelta(seconds=2 * i)).isoformat()),
                    Location(31.9539, 35.9106, "browser_gps"),
                )
                time.sleep(0.003)
        self.assertTrue(assistant.prompts)
        for prompt in assistant.prompts:
            for private in ("Huda", "31.95", "35.91"):
                self.assertNotIn(private, prompt)

    def test_context_judge_can_be_switched_off(self):
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"CONTEXT_JUDGE": "off"}), tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(self.runtime(folder).detector.judge)

    def test_closing_a_case_keeps_the_episode_count_but_reset_clears_it(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = self.runtime(folder)
            start = datetime.now(timezone.utc)
            for i, bpm in enumerate([130] * 5 + [72] * 15):
                runtime.process_window(make_window(bpm, 0.01, seed=i, timestamp=(start + timedelta(seconds=2 * i)).isoformat()))
            self.assertEqual(runtime.snapshot()["context"]["facts"]["episodes_last_hour"], 1)
            runtime.clear_case()
            self.assertEqual(runtime.detector.context.episodes(start + timedelta(seconds=40)), 1)
            runtime.reset()
            self.assertEqual(runtime.detector.context.episodes(start + timedelta(seconds=40)), 0)


if __name__ == "__main__":
    unittest.main()


class QuietMonitoringTests(unittest.TestCase):
    """Times the wearer is deliberately not asked are logged only: console, page, monitoring.jsonl."""

    @classmethod
    def setUpClass(cls):
        cls.estimator = HeartRateEstimator()

    def feed(self, runtime, steps):
        start, t = datetime.now(timezone.utc), 0
        for seconds, bpm, movement in steps:
            for _ in range(0, seconds, 2):
                runtime.process_window(
                    make_window(bpm, movement, seed=t, timestamp=(start + timedelta(seconds=t)).isoformat())
                )
                t += 2
        return runtime.snapshot()

    def runtime(self, folder, **settings):
        return SimulatorRuntime(
            settings=Settings(countdown_seconds=300, wearer_name="Huda", **settings), estimator=self.estimator,
            finder=FixedFinder(), sms=DryRunSmsSender(), caller=DryRunCaller(),
            log_path=Path(folder) / "cases.jsonl", assistant=TriageAssistant(LLMConfig()),
        )

    def test_exercise_and_a_settled_pulse_are_logged_once_each_and_never_asked(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = self.runtime(folder)
            snapshot = self.feed(runtime, [(20, 72, 0.01), (90, 150, 0.6), (240, 80, 0.01),
                                           (40, 130, 0.01), (60, 80, 0.01)])
            self.assertEqual(snapshot["phase"], "normal")  # never asked
            events = [entry["event"] for entry in snapshot["context"]["quiet_log"]]
            self.assertEqual(events, ["moving", "recovering", "watching_silently", "back_in_range"])
            written = [json.loads(line) for line in (Path(folder) / "monitoring.jsonl").read_text().splitlines()]
            self.assertEqual([entry["event"] for entry in written], events)
            self.assertEqual(set(written[0]), {"time", "event", "note", "hr_bpm"})
            self.assertNotIn("Huda", (Path(folder) / "monitoring.jsonl").read_text())
            runtime.reset()
            self.assertEqual(runtime.snapshot()["context"]["quiet_log"], [])

    def test_the_setting_reaches_the_detector(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.runtime(folder).detector.config.mild_watch_seconds, 120)
            runtime = self.runtime(folder, mild_watch_seconds=40)
            self.assertEqual(runtime.detector.config.mild_watch_seconds, 40)
            snapshot = self.feed(runtime, [(20, 72, 0.01), (60, 130, 0.01)])
            self.assertEqual(snapshot["phase"], "wearer_check")
            self.assertEqual(snapshot["prompt"], "Abnormal heart rate. Alerting your contact unless you tap I'm OK.")

    def test_the_page_has_an_im_ok_button(self):
        page = Path(__file__).resolve().parents[1] / "smartwatch_simulator"
        html = (page / "index.html").read_text(encoding="utf-8")
        script = (page / "script.js").read_text(encoding="utf-8")
        for button in ("btnImOk", "btnNeedHelp", "btnCancelExercise", "btnCancelFalse"):
            self.assertIn(f'id="{button}"', html)
        self.assertIn('answerWearer({ kind: "dismiss", reason: "fine" }, "home")', script)
