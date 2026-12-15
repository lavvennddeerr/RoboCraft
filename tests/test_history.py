"""The local SQLite event log ("سجل الأحداث"): display only, never stops the watch."""
import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

from ai_agent.history import HISTORY_PATH, EventLog
from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.models import Hospital, Location
from ai_agent.settings import Settings
from ai_agent.simulator import SimulatorRuntime, build_handler
from ai_agent.tools import DryRunCaller, DryRunSmsSender
from data_processing.synthetic import make_window

START = datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc)
HERE = Location(32.5556, 35.8469, "simulated")
GPS = Location(31.95221, 35.91048, "browser_gps")  # the page's live position


class SettableEstimator:
    def __init__(self, bpm):
        self.bpm = bpm

    def estimate_features(self, _values):
        return self.bpm


class FixedFinder:
    def find(self, location, limit=5):
        return [Hospital("Test Hospital", 32.56, 35.85, 1.0, emergency=True)]


def runtime_with(history, estimator, folder, **settings):
    return SimulatorRuntime(
        Settings(location=HERE, countdown_seconds=5, approval_seconds=5, **settings), estimator,
        FixedFinder(), DryRunSmsSender(), DryRunCaller(), log_path=Path(folder) / "cases.jsonl",
        assistant=TriageAssistant(LLMConfig(), lambda *_: None), history=history,
    )


def feed(runtime, estimator, steps, start=0):
    """steps: [(seconds, bpm)] at rest, one window every 2 s."""
    t = start
    for seconds, bpm in steps:
        estimator.bpm = bpm
        for _ in range(0, seconds, 2):
            window = make_window(bpm, 0.01, seed=t, timestamp=(START + timedelta(seconds=t)).isoformat())
            runtime.process_window(window, GPS)
            t += 2
    return t


def wait_until_done(runtime, seconds=20):
    for _ in range(int(seconds / 0.05)):
        if runtime.snapshot()["phase"] in ("complete", "error"):
            return runtime.snapshot()["phase"]
        threading.Event().wait(0.05)
    return runtime.snapshot()["phase"]


class EventLogTests(unittest.TestCase):
    def test_add_recent_and_clear(self):
        with tempfile.TemporaryDirectory() as folder:
            log = EventLog(Path(folder) / "history.sqlite3")
            log.add("reading", "signal ok", 72.04, START)
            log.add("reading", "signal ok", 74.0, START)
            log.add("alert", "persistent_abnormal_hr (rest)", 150.0, START)
            log.add("not_a_kind", "ignored")
            log.add("approval", "x" * 500)
            data = log.recent()
            self.assertEqual(data["readings"], 2)
            self.assertEqual(data["last_reading"]["hr_bpm"], 74.0)
            self.assertEqual([e["kind"] for e in data["events"]], ["approval", "alert"])  # newest first
            self.assertEqual(len(data["events"][0]["detail"]), 160)
            cleared = log.clear()
            self.assertEqual((cleared["readings"], cleared["events"]), (0, []))

    def test_switched_off_does_nothing(self):
        log = EventLog(None)
        log.add("alert", "x", 150)
        self.assertEqual(log.recent()["events"], [])
        self.assertFalse(log.recent()["enabled"])

    def test_a_broken_database_never_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            log = EventLog(Path(folder))  # a folder, not a file: sqlite cannot open it
            log.add("alert", "x", 150)
            self.assertIn("unavailable", log.error)
            self.assertIn("unavailable", log.recent()["error"])
            log.clear()

    def test_the_database_is_ignored_by_git(self):
        root = Path(__file__).resolve().parents[1]
        ignored = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(HISTORY_PATH.relative_to(root).as_posix(), ignored)


class RuntimeHistoryTests(unittest.TestCase):
    def test_a_case_is_logged_from_reading_to_the_end_without_private_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.sqlite3"
            estimator = SettableEstimator(150)
            runtime = runtime_with(EventLog(path), estimator, folder)
            feed(runtime, estimator, [(60, 150)])
            self.assertEqual(wait_until_done(runtime), "complete")
            kinds = [e["kind"] for e in reversed(runtime.history.recent()["events"])]
            self.assertEqual(kinds, ["alert", "wearer_question", "wearer_answer", "approval", "case_end"])
            events = {e["kind"]: e["detail"] for e in runtime.history.recent()["events"]}
            self.assertEqual(events["wearer_answer"], "no answer in time")
            self.assertEqual(events["approval"], "no answer in time (in the browser)")
            self.assertEqual(events["case_end"], "approval_timeout")
            self.assertGreater(runtime.history.recent()["readings"], 10)
            connection = sqlite3.connect(path)
            try:
                everything = json.dumps(connection.execute("SELECT * FROM events").fetchall())
            finally:
                connection.close()
            for private in ("32.55", "35.84", "ntfy", "Test Hospital", "+962"):
                self.assertNotIn(private, everything)

    def test_answer_and_refusal_are_logged(self):
        with tempfile.TemporaryDirectory() as folder:
            estimator = SettableEstimator(150)
            runtime = runtime_with(EventLog(Path(folder) / "h.sqlite3"), estimator, folder)
            feed(runtime, estimator, [(60, 150)])
            for _ in range(100):
                if runtime.snapshot()["phase"] == "wearer_check":
                    break
                threading.Event().wait(0.05)
            runtime.respond_wearer("need_help")
            for _ in range(100):
                if runtime.snapshot()["phase"] == "approval":
                    break
                threading.Event().wait(0.05)
            runtime.respond_approval(False)
            wait_until_done(runtime)
            events = {e["kind"]: e["detail"] for e in runtime.history.recent()["events"]}
            self.assertEqual(events["wearer_answer"], "asked for help")
            self.assertEqual(events["approval"], "refused in the browser")
            self.assertEqual(events["case_end"], "not_approved")

    def test_recovery_is_logged(self):
        with tempfile.TemporaryDirectory() as folder:
            estimator = SettableEstimator(72)
            runtime = runtime_with(EventLog(Path(folder) / "h.sqlite3"), estimator, folder)
            feed(runtime, estimator, [(20, 72), (40, 130), (20, 80)])  # silent watch, then back
            events = runtime.history.recent()["events"]
            self.assertIn("recovery", [e["kind"] for e in events])
            self.assertNotIn("alert", [e["kind"] for e in events])

    def test_the_watch_keeps_working_when_the_database_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            estimator = SettableEstimator(150)
            runtime = runtime_with(EventLog(Path(folder)), estimator, folder)  # cannot open
            feed(runtime, estimator, [(60, 150)])
            self.assertEqual(wait_until_done(runtime), "complete")  # the case ran as before
            self.assertIn("unavailable", runtime.history.recent()["error"])


class HistoryHttpTests(unittest.TestCase):
    def test_read_and_clear_over_http(self):
        with tempfile.TemporaryDirectory() as folder:
            log = EventLog(Path(folder) / "h.sqlite3")
            log.add("alert", "persistent_abnormal_hr (rest)", 150, START)
            runtime = runtime_with(log, SettableEstimator(72), folder)
            server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(runtime))
            server.daemon_threads = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(f"{base}/api/history") as response:
                    self.assertEqual(json.loads(response.read())["events"][0]["kind"], "alert")
                request = urllib.request.Request(
                    f"{base}/api/history/clear", data=b"{}", method="POST",
                    headers={"Content-Type": "application/json", "Origin": base},
                )
                with urllib.request.urlopen(request) as response:
                    self.assertEqual(json.loads(response.read())["events"], [])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
