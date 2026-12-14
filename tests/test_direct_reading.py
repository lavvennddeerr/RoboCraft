"""A low pulse typed in "جرّب حالتك" is sent as a direct reading (not read from the PPG wave)."""
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.models import Hospital
from ai_agent.settings import Settings
from ai_agent.simulator import SimulatorRuntime, build_handler, check_direct_bpm
from ai_agent.tools import DryRunCaller, DryRunSmsSender
from data_processing.synthetic import make_window

START = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)


class ModelLikeEstimator:
    """Like the real model with a slow pulse: always a normal-looking number."""

    def estimate_features(self, _values):
        return 71.0


class FixedFinder:
    def find(self, location, limit=5):
        return [Hospital("Test Hospital", 32.56, 35.85, 1.0, emergency=True)]


def make_runtime(folder):
    return SimulatorRuntime(
        Settings(countdown_seconds=300, approval_seconds=5), ModelLikeEstimator(), FixedFinder(),
        DryRunSmsSender(), DryRunCaller(), log_path=Path(folder) / "cases.jsonl",
        assistant=TriageAssistant(LLMConfig(), lambda *_args: None),
    )


def play(runtime, bpm, movement, seconds, direct):
    """Windows every 2 s; returns (seconds until the wearer is asked or None, last snapshot)."""
    snapshot = None
    for i in range(seconds // 2):
        stamp = (START + timedelta(seconds=2 * i)).isoformat()
        window = make_window(bpm, movement, seed=i, timestamp=stamp)
        snapshot = runtime.process_window(window, direct_bpm=bpm if direct else None)
        if snapshot["phase"] in ("processing", "wearer_check"):
            return 2 * i, snapshot
    return None, snapshot


class DirectReadingTests(unittest.TestCase):
    def test_35_at_rest_is_asked_about_after_about_30_seconds(self):
        with tempfile.TemporaryDirectory() as folder:
            asked, snapshot = play(make_runtime(folder), 35, 0.01, 120, direct=True)
            self.assertIsNotNone(asked)
            self.assertLessEqual(asked, 40)
            self.assertEqual(snapshot["hr_bpm"], 35.0)
            self.assertTrue(snapshot["direct_reading"])

    def test_45_at_rest_is_inside_the_limits_and_not_asked(self):
        with tempfile.TemporaryDirectory() as folder:
            asked, snapshot = play(make_runtime(folder), 45, 0.01, 180, direct=True)
            self.assertIsNone(asked)
            self.assertEqual(snapshot["hr_bpm"], 45.0)

    def test_without_a_direct_reading_the_signal_path_is_used(self):
        with tempfile.TemporaryDirectory() as folder:
            asked, snapshot = play(make_runtime(folder), 35, 0.01, 120, direct=False)
            self.assertIsNone(asked)  # the known limit: the model reads a normal number
            self.assertEqual(snapshot["hr_bpm"], 71.0)
            self.assertFalse(snapshot["direct_reading"])

    def test_the_direct_reading_goes_through_the_agent_and_human_approval(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = make_runtime(folder)
            play(runtime, 35, 0.01, 120, direct=True)
            for _ in range(100):
                if runtime.snapshot()["phase"] == "wearer_check":
                    break
                threading.Event().wait(0.05)
            self.assertEqual(runtime.snapshot()["phase"], "wearer_check")  # the same question
            runtime.respond_wearer("dismiss", "fine")
            for _ in range(100):
                if runtime.snapshot()["phase"] in ("complete", "error"):
                    break
                threading.Event().wait(0.05)
            self.assertEqual(runtime.snapshot()["phase"], "complete")

    def test_only_numbers_from_30_to_below_100(self):
        for good in (30, 35, 49.5, 99):
            self.assertEqual(check_direct_bpm(good), float(good))
        for bad in (29, 100, 150, "35", True, None, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_direct_bpm(bad)


class DirectReadingHttpTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(make_runtime(self.folder.name)))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.folder.cleanup()

    def post_window(self, **extra):
        body = json.loads(make_window(35, 0.01, timestamp=START.isoformat()).to_json()) | extra
        request = urllib.request.Request(
            f"{self.base}/api/window", data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", "Origin": self.base},
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, None

    def test_page_can_send_a_direct_reading(self):
        status, snapshot = self.post_window(direct_bpm=35)
        self.assertEqual(status, 200)
        self.assertEqual((snapshot["hr_bpm"], snapshot["direct_reading"]), (35.0, True))

    def test_a_high_direct_reading_is_refused(self):
        status, _ = self.post_window(direct_bpm=150)
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
