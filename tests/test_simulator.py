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
