"""Regression tests for the bugs found in the project review (one test group per bug)."""

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

from ai_agent.agent import EmergencyAgent, Outcome
from ai_agent.calibration import run_auto_patient_flow
from ai_agent.detector import DetectorConfig, EmergencyDetector
from ai_agent.interaction import ScriptedInteraction
from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.models import AlertInfo, Contact, Hospital, Location, PatientProfile, ToolError
from ai_agent.settings import Settings, settings_from_env
from ai_agent.simulator import SimulatorRuntime, build_handler
from ai_agent.tools import DryRunCaller, DryRunSmsSender, OpenStreetMapFinder
from data_processing.synthetic import make_window

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)
ALERT = AlertInfo(NOW, 150.0, 30.0, safe_range=(40, 120))
HERE = Location(32.5556, 35.8469, "simulated")
HOSPITAL = Hospital("Test Hospital", 32.56, 35.85, 1.0, emergency=True)


def offline_assistant():
    return TriageAssistant(LLMConfig(), lambda *_args: None)


class FailingFinder:
    def find(self, location, limit=5):
        raise ToolError("map service unreachable")


class FixedFinder:
    def find(self, location, limit=5):
        return [HOSPITAL]


class FixedEstimator:
    """Returns a chosen heart rate for every window, so tests control the reading."""

    def __init__(self, bpm):
        self.bpm = bpm

    def estimate_features(self, _values):
        return self.bpm


# ---- 1. briefing / agent with no hospital --------------------------------------------------


class NoHospitalBriefingTests(unittest.TestCase):
    def test_briefing_without_hospital_does_not_crash(self):
        result = offline_assistant().briefing(ALERT, HERE, None, "contacts")
        self.assertIn("Nearest listed hospital: unavailable.", result.text)

    def test_contacts_are_still_told_when_the_map_fails_with_an_assistant(self):
        sms = DryRunSmsSender()
        agent = EmergencyAgent(
            FailingFinder(), sms, DryRunCaller(), ScriptedInteraction(),
            Settings(contacts=(Contact("Mother", "+962790000001"),)),
            clock=lambda: NOW, assistant=offline_assistant(),
        )
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.NO_HOSPITAL)
        self.assertEqual(result.sms_sent, 1)

    def test_a_broken_assistant_falls_back_to_the_templates(self):
        class Broken:
            def contextualize_alert(self, _alert):
                raise RuntimeError("bug")

            def briefing(self, *_args, **_kwargs):
                raise RuntimeError("bug")

        sms = DryRunSmsSender()
        agent = EmergencyAgent(
            FixedFinder(), sms, DryRunCaller(), ScriptedInteraction(approve_number=1),
            Settings(contacts=(Contact("Mother", "+962790000001"),)),
            clock=lambda: NOW, assistant=Broken(),
        )
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)
        self.assertIn("smartwatch detected", sms.sent[0][1])


# ---- 2. wearer text classification -------------------------------------------------------------


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.assistant = offline_assistant()

    def intent(self, text):
        return self.assistant.interpret_response(text, ALERT).intent

    def test_negated_or_ambiguous_answers_are_not_dismissed(self):
        for text in (
            "I'm not fine",
            "I don't think i'm fine at all",
            "I ran out of breath and feel weird",
            "I ran a fever",
            "درجة حرارتي عالية وقلبي يدق",
            "مش بخير",
            "انا مش منيح",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.intent(text), "need_help")

    def test_clear_safe_answers_are_still_dismissed(self):
        for text in (
            "I'm fine",
            "I'm fine, I just ran up the stairs",
            "I'm ok, I was exercising",
            "false alarm, all good",
            "أنا بخير، صعدت الدرج للتو",
            "أنا بخير",
            "أنا تمام، كنت أتمرن",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.intent(text), "dismiss")

    def test_exercise_without_saying_fine_asks_for_help(self):
        # Without a plain "I'm fine" a typed reply is not clear enough; the cancel button
        # "كنت أتمرن" still dismisses directly.
        for text in ("I just ran up the stairs", "I was exercising", "صعدت الدرج للتو", "كنت أتمرن"):
            with self.subTest(text=text):
                self.assertEqual(self.intent(text), "need_help")


# ---- 10 / 11. briefing labels ---------------------------------------------------------------


class BriefingLabelTests(unittest.TestCase):
    def test_limits_shown_are_the_real_ones(self):
        alert = AlertInfo(NOW, 150.0, 30.0, safe_range=(50, 110))
        text = offline_assistant().briefing(alert, HERE, HOSPITAL, "contacts").text
        self.assertIn("Detector limits: 50–110 BPM.", text)
        self.assertNotIn("40–120", text)

    def test_source_is_fallback_when_model_summary_is_rejected(self):
        def transport(*_args):
            reply = {"summary": "Heart attack likely."}  # forbidden word -> rejected
            return json.dumps({"choices": [{"message": {"content": json.dumps(reply)}}]}).encode()

        config = LLMConfig("openai", "key", "model", "http://127.0.0.1:8000/v1", 1.0)
        result = TriageAssistant(config, transport).briefing(ALERT, HERE, HOSPITAL, "contacts")
        self.assertEqual(result.source, "fallback")


# ---- 7. calibration console output ----------------------------------------------------------


class CalibrationOutputTests(unittest.TestCase):
    def test_flow_prints_without_unicode_errors(self):
        stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        with redirect_stdout(stream):
            profile, detector = run_auto_patient_flow([70, 71, 70, 70, 71, 70])
        self.assertIsNotNone(profile)
        self.assertIsNotNone(detector)


# ---- 9. blank settings ----------------------------------------------------------------------


class BlankSettingsTests(unittest.TestCase):
    def test_blank_values_use_defaults(self):
        settings = settings_from_env(
            {"LOCATION_LAT": "", "LOCATION_LON": " ", "COUNTDOWN_SECONDS": "", "PATIENT_REST_MIN_BPM": ""}
        )
        self.assertEqual(settings, settings_from_env({}))

    def test_the_silent_watch_length_is_a_setting(self):
        self.assertEqual(settings_from_env({}).mild_watch_seconds, 120)
        self.assertEqual(settings_from_env({"MILD_WATCH_SECONDS": "90"}).mild_watch_seconds, 90)
        self.assertEqual(settings_from_env({"MILD_WATCH_SECONDS": "0"}).mild_watch_seconds, 0)  # off
        with self.assertRaises(ValueError):
            settings_from_env({"MILD_WATCH_SECONDS": "-5"})
        with self.assertRaises(ValueError):
            settings_from_env({"MILD_WATCH_SECONDS": "601"})

    def test_bad_number_names_the_setting(self):
        with self.assertRaisesRegex(ValueError, "LOCATION_LAT"):
            settings_from_env({"LOCATION_LAT": "north"})


# ---- 12. map search time budget -------------------------------------------------------------


class MapBudgetTests(unittest.TestCase):
    def test_search_stops_when_the_budget_is_spent(self):
        now = [0.0]
        tries = []

        def slow_download(url, query, timeout):
            tries.append(timeout)
            now[0] += timeout
            raise TimeoutError()

        finder = OpenStreetMapFinder(
            timeout=30.0, budget_seconds=45.0, download=slow_download, clock=lambda: now[0]
        )
        with self.assertRaises(ToolError):
            finder.find(HERE)
        self.assertEqual(tries, [30.0, 15.0])
        self.assertLessEqual(now[0], 45.0)


# ---- 3 / 4 / 5 / 6. simulator runtime -------------------------------------------------------


class SimulatorFixTests(unittest.TestCase):
    def make_runtime(self, folder, bpm, settings=None, detector=None):
        return SimulatorRuntime(
            settings=settings or Settings(countdown_seconds=5, approval_seconds=5),
            estimator=FixedEstimator(bpm),
            finder=FixedFinder(),
            sms=DryRunSmsSender(),
            caller=DryRunCaller(),
            detector=detector or EmergencyDetector(DetectorConfig(persist_seconds=2)),
            log_path=Path(folder) / "cases.jsonl",
            assistant=offline_assistant(),
        )

    @staticmethod
    def windows(count, start=None):
        start = start or datetime.now(timezone.utc)
        for index in range(count):
            yield make_window(
                74, 0.01, seed=index, timestamp=(start + timedelta(seconds=2 * index)).isoformat()
            )

    @staticmethod
    def wait_for(runtime, phase):
        import time

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if runtime.snapshot()["phase"] == phase:
                return runtime.snapshot()
            time.sleep(0.01)
        raise AssertionError(f"phase {phase!r} not reached: {runtime.snapshot()['phase']}")

    def test_out_of_range_calibration_readings_are_skipped_not_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            # A long persistence time, so this test sees the calibration and not the alert
            # (detection keeps running during calibration: 170 BPM at rest is "watching").
            detector = EmergencyDetector(DetectorConfig(persist_seconds=600))
            runtime = self.make_runtime(folder, bpm=170.0, detector=detector)
            runtime.select_mode("patient")
            for window in self.windows(3):
                snapshot = runtime.process_window(window)
        self.assertEqual(snapshot["calibration"]["skipped"], 3)
        self.assertEqual(snapshot["calibration"]["count"], 0)
        self.assertEqual(snapshot["phase"], "watching")

    def test_dismissal_keeps_the_patient_profile_and_starts_cooldown(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = self.make_runtime(folder, bpm=74.0)
            runtime.select_mode("patient")
            start = datetime.now(timezone.utc)
            for window in self.windows(6, start):
                runtime.process_window(window)
            profile = runtime.snapshot()["profile"]
            self.assertIsNotNone(profile)

            runtime.estimator.bpm = 150.0
            for window in self.windows(3, start + timedelta(seconds=20)):
                runtime.process_window(window)
            self.wait_for(runtime, "wearer_check")
            runtime.respond_wearer("dismiss", "exercise")
            self.wait_for(runtime, "complete")

            snapshot = runtime.clear_case()
            self.assertEqual(snapshot["mode"], "patient")
            self.assertEqual(snapshot["profile"], profile)
            self.assertEqual(snapshot["phase"], "normal")
            later = next(self.windows(1, start + timedelta(seconds=40)))
            self.assertEqual(runtime.process_window(later)["reason"], "snoozed")

    def test_jury_rejects_baselines_calibration_cannot_learn(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = self.make_runtime(folder, bpm=74.0)
            # calibration never learns a resting rate outside 40-120 BPM
            for baseline in (200, 150, 113, 47):
                with self.assertRaisesRegex(ValueError, "between 48 and 112"):
                    runtime.assess("patient", 100, baseline)
            for baseline in (48, 112):
                self.assertEqual(runtime.assess("patient", baseline, baseline)["verdict"], "normal")
            self.assertEqual(runtime.assess("patient", 130, 112)["verdict"], "high")

    def test_env_patient_limits_are_used_in_normal_mode(self):
        settings = Settings(
            countdown_seconds=5,
            approval_seconds=5,
            patient_profile=PatientProfile("customized", 50.0, 100.0),
        )
        with tempfile.TemporaryDirectory() as folder:
            runtime = self.make_runtime(folder, bpm=110.0, settings=settings)
            runtime.select_mode("normal")
            snapshot = runtime.process_window(next(self.windows(1)))
        self.assertEqual(snapshot["limits"]["rest_max_bpm"], 100.0)
        self.assertEqual(snapshot["detector_status"], "watching")
        self.assertEqual(runtime.assess("normal", 110)["verdict"], "high")


# ---- 8. cross-site requests -----------------------------------------------------------------


class CrossSiteTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        runtime = SimulatorRuntime(
            Settings(), FixedEstimator(74.0), FixedFinder(), DryRunSmsSender(), DryRunCaller(),
            log_path=Path(self.folder.name) / "cases.jsonl", assistant=offline_assistant(),
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(runtime))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.folder.cleanup()

    def post(self, headers, body=b'{"mode": "patient"}'):
        request = urllib.request.Request(
            f"{self.base}/api/mode", data=body, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code

    def test_same_origin_json_is_accepted(self):
        status = self.post({"Content-Type": "application/json", "Origin": self.base})
        self.assertEqual(status, 200)

    def test_other_site_is_refused(self):
        status = self.post({"Content-Type": "application/json", "Origin": "https://evil.example"})
        self.assertEqual(status, 403)

    def test_form_style_post_is_refused(self):
        self.assertEqual(self.post({"Content-Type": "text/plain"}), 415)

    def test_published_on_another_port_still_works(self):
        # docker -p 18765:8765: the browser sends Host and Origin with the host's port
        status = self.post(
            {
                "Content-Type": "application/json",
                "Host": "localhost:18765",
                "Origin": "http://localhost:18765",
            }
        )
        self.assertEqual(status, 200)

    def test_origin_must_match_the_page_exactly(self):
        status = self.post(
            {
                "Content-Type": "application/json",
                "Host": "localhost:18765",
                "Origin": "http://localhost:9999",
            }
        )
        self.assertEqual(status, 403)

    def test_foreign_host_header_is_refused(self):
        status = self.post({"Content-Type": "application/json", "Host": "attacker.example:80"})
        self.assertEqual(status, 403)


if __name__ == "__main__":
    unittest.main()
