"""The "دليل النبض" button: a case name from the model, checked by code; information only."""
import json
import os
import re
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from ai_agent import pulse_guide
from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.settings import Settings, load_settings
from ai_agent.simulator import SimulatorRuntime, build_handler
from ai_agent.tools import DryRunCaller, DryRunSmsSender
from data_processing.hr_estimator import HeartRateEstimator
from data_processing.synthetic import make_window

PAGE = Path(__file__).resolve().parents[1] / "smartwatch_simulator"


class FakeModel:
    """Stands in for the local model: returns a fixed answer, optionally slowly."""

    enabled = True

    def __init__(self, answer, delay=0.0):
        self.answer, self.delay, self.calls = answer, delay, []

    def ask_json(self, system, prompt):
        self.calls.append(json.loads(prompt))
        time.sleep(self.delay)
        return self.answer

    def report_job(self, *args, **kwargs):
        pass

    def status(self):
        return {"enabled": True, "provider": "fake", "mode": "local model", "warning": None, "jobs": {}}


class CaseChoiceTests(unittest.TestCase):
    def test_code_uses_the_page_ranges_not_the_alert_limits(self):
        for hr, movement, case in [(72, 0.01, "normal"), (60, 0.01, "normal"), (100, 0.01, "normal"),
                                   (101, 0.01, "high_rest"), (150, 0.6, "high_exercise"),
                                   (110, 0.08, "high_rest"), (59, 0.01, "low"), (45, 0.3, "low")]:
            with self.subTest(hr=hr, movement=movement):
                self.assertEqual(pulse_guide.code_case(hr, movement), case)

    def test_a_fitting_model_answer_is_used(self):
        model = FakeModel({"case": "high_exercise"})
        guide = pulse_guide.choose(140, 0.5, [120, 130, 140], None, model)
        self.assertEqual((guide.case, guide.source), ("high_exercise", "llm"))

    def test_the_model_gets_watch_data_only(self):
        model = FakeModel({"case": "normal"})
        pulse_guide.choose(72, 0.01, [70, 71, 72], 70.0, model)
        self.assertEqual(set(model.calls[0]), {"pulse_bpm", "movement_g", "trend_bpm", "expected_bpm"})

    def test_near_a_border_the_model_may_pick_either_side(self):
        self.assertEqual(pulse_guide.choose(98, 0.01, [], None, FakeModel({"case": "high_rest"})).source, "llm")
        self.assertEqual(pulse_guide.choose(98, 0.01, [], None, FakeModel({"case": "normal"})).source, "llm")

    def test_the_expected_pulse_can_make_a_low_pulse_normal_for_this_person(self):
        guide = pulse_guide.choose(52, 0.01, [52, 52], 50.0, FakeModel({"case": "normal"}))
        self.assertEqual((guide.case, guide.source), ("normal", "llm"))
        guide = pulse_guide.choose(52, 0.01, [52, 52], None, FakeModel({"case": "normal"}))
        self.assertEqual((guide.case, guide.source), ("low", "code"))

    def test_a_wrong_or_broken_answer_is_replaced_by_code(self):
        for answer in [{"case": "low"}, {"case": "panic"}, {"case": None}, {}, None, ["normal"],
                       {"case": "high_exercise"}]:
            with self.subTest(answer=answer):
                guide = pulse_guide.choose(130, 0.01, [], None, FakeModel(answer))
                self.assertEqual((guide.case, guide.source), ("high_rest", "code"))

    def test_more_than_the_time_limit_means_code_picks(self):
        model = FakeModel({"case": "normal"}, delay=0.5)
        started = time.monotonic()
        guide = pulse_guide.choose(72, 0.01, [], None, model, seconds=0.1)
        self.assertLess(time.monotonic() - started, 0.4)
        self.assertEqual((guide.case, guide.source), ("normal", "code"))
        self.assertIn("10 s", guide.note)
        self.assertEqual(pulse_guide.MODEL_SECONDS, 10.0)

    def test_model_off_or_watch_busy_means_code_picks_without_asking(self):
        off = TriageAssistant(LLMConfig())
        self.assertEqual(pulse_guide.choose(45, 0.01, [], None, off).source, "code")
        model = FakeModel({"case": "low"})
        guide = pulse_guide.choose(45, 0.01, [], None, model, use_model=False)
        self.assertEqual((guide.case, guide.source), ("low", "code"))
        self.assertEqual(model.calls, [])

    def test_links_are_fixed_trusted_pages_with_no_reading_in_them(self):
        for case in pulse_guide.CASES:
            with self.subTest(case=case):
                url = pulse_guide.link(case)
                self.assertTrue(url.startswith("https://www.mayoclinic.org/ar/"))
                self.assertIn(url.split("#")[0], pulse_guide.PAGES.values())
                shown = pulse_guide.Guide(case, "code", "").to_dict(137.4, 0.012)
                self.assertEqual(shown["url"], url)
                self.assertNotIn("137", url)
                self.assertTrue(shown["highlighted"])

    def test_each_link_highlights_its_sentence(self):
        expected = {
            "normal": ("faq-20057979", "بين 60 و 100 نبضة"),
            "high_rest": ("syc-20355127", "تزيد عن 100 نبضة"),
            "high_exercise": ("syc-20355127", "أثناء ممارسة التمارين أو استجابة للتوتر"),
            "low": ("syc-20355474", "أقل من 60 نبضة"),
        }
        for case, (page, phrase) in expected.items():
            with self.subTest(case=case):
                url = pulse_guide.link(case)
                address, fragment = url.split("#:~:text=")
                self.assertTrue(address.endswith(page))
                self.assertEqual(urllib.parse.unquote(fragment), phrase)
                self.assertNotRegex(fragment, r"[ ؀-ۿ,&-]")  # fully URL-encoded

    def test_the_watch_line_is_fixed_text_not_model_text(self):
        model = FakeModel({"case": "normal", "line": "You are perfectly fine, no doctor needed"})
        shown = pulse_guide.choose(72, 0.01, [], None, model).to_dict(72, 0.01)
        self.assertEqual(shown["line"], pulse_guide.CASES["normal"][1])
        self.assertNotIn("doctor", json.dumps(shown))


class RuntimeGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.estimator = HeartRateEstimator()

    def runtime(self, folder, assistant):
        runtime = SimulatorRuntime(
            settings=Settings(countdown_seconds=300), estimator=self.estimator, finder=None,
            sms=DryRunSmsSender(), caller=DryRunCaller(), log_path=Path(folder) / "cases.jsonl",
            assistant=assistant,
        )
        runtime.detector.judge = None  # only the guide may use the fake model in these tests
        return runtime

    def feed(self, runtime, bpm, count, movement=0.01):
        start = datetime.now(timezone.utc) - timedelta(minutes=5)
        for i in range(count):
            runtime.process_window(
                make_window(bpm, movement, seed=i, timestamp=(start + timedelta(seconds=2 * i)).isoformat())
            )

    def test_no_reading_yet(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                self.runtime(folder, TriageAssistant(LLMConfig())).pulse_guide()

    def test_the_button_changes_nothing_in_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            model = FakeModel({"case": "normal"})
            runtime = self.runtime(folder, model)
            self.feed(runtime, 72, 10)
            before = runtime.snapshot()
            detector_before = dict(vars(runtime.detector))
            shown = runtime.pulse_guide()
            self.assertEqual((shown["case"], shown["source"]), ("normal", "llm"))
            after = runtime.snapshot()
            for key in ("phase", "detector_status", "reason", "hr_bpm", "context", "agent", "result"):
                self.assertEqual(before[key], after[key], key)
            self.assertEqual(dict(vars(runtime.detector)), detector_before)

    def test_the_model_is_not_asked_during_a_silent_watch(self):
        with tempfile.TemporaryDirectory() as folder:
            model = FakeModel({"case": "high_rest"})
            runtime = self.runtime(folder, model)
            self.feed(runtime, 130, 10)
            self.assertEqual(runtime.snapshot()["phase"], "watching")
            shown = runtime.pulse_guide()
            self.assertEqual((shown["case"], shown["source"]), ("high_rest", "code"))
            self.assertEqual(model.calls, [])

    def test_the_endpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = self.runtime(folder, TriageAssistant(LLMConfig()))
            self.feed(runtime, 72, 10)
            server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(runtime))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/api/pulse-guide", data=b"{}",
                headers={"Content-Type": "application/json"}, method="POST",
            )
            shown = json.loads(urllib.request.urlopen(request, timeout=10).read())
            self.assertEqual(set(shown), {"case", "line", "source", "note", "hr_bpm", "movement", "url", "highlighted"})
            self.assertEqual(shown["source"], "code")


class PageTests(unittest.TestCase):
    def test_the_button_and_view_are_inside_the_watch_screen(self):
        html = (PAGE / "index.html").read_text(encoding="utf-8")
        screen = html[html.index('id="watchScreen"'):html.index('<footer class="screen-dots">')]
        for text in ('id="btnOpenGuide"', "دليل النبض", 'id="viewGuide"', "نبضك الآن",
                     "افهم نبضك", "معلومات عامة وليست تشخيصاً", 'id="btnGuideBack"', "رجوع"):
            self.assertIn(text, screen)
        link = re.search(r'<a id="guideLink"[^>]*>', html, re.S).group(0)
        self.assertIn('target="_blank"', link)
        self.assertIn('rel="noopener noreferrer"', link)

    def test_alerts_and_questions_close_the_guide(self):
        script = (PAGE / "script.js").read_text(encoding="utf-8")
        closes = re.search(r"const GUIDE_CLOSES_ON = \[([^\]]*)\]", script).group(1)
        for phase in ("wearer_check", "approval", "processing", "alert"):
            self.assertIn(f'"{phase}"', closes)


@unittest.skipUnless(os.environ.get("LLM_LIVE_TEST") == "1", "set LLM_LIVE_TEST=1 to use the real model")
class RealModelGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        environment = mock.patch.dict(os.environ)
        environment.start()
        cls.addClassCleanup(environment.stop)
        load_settings()
        cls.assistant = TriageAssistant.from_env()
        if not cls.assistant.enabled:
            raise unittest.SkipTest("the local model is not configured in .env")

    def test_clear_readings(self):
        for hr, movement, trend, case in [(72, 0.01, [71, 72, 72], "normal"),
                                          (130, 0.01, [128, 129, 130], "high_rest"),
                                          (150, 0.6, [140, 146, 150], "high_exercise"),
                                          (45, 0.01, [46, 45, 45], "low")]:
            with self.subTest(hr=hr, movement=movement):
                guide = pulse_guide.choose(hr, movement, trend, None, self.assistant)
                self.assertEqual(guide.case, case)
                self.assertEqual(guide.source, "llm", guide.note)


if __name__ == "__main__":
    unittest.main()
