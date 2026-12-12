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


if __name__ == "__main__":
    unittest.main()
