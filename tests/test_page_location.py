"""What the watch page shows about the location, and the event log without repeated lines."""
import json
import re
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from ai_agent.history import EventLog
from tests.test_history import START, SettableEstimator, feed, runtime_with, wait_until_done

ROOT = Path(__file__).resolve().parents[1]
COORDINATES = re.compile(r"-?\d{1,3}\.\d{3,},\s*-?\d{1,3}\.\d{3,}|openstreetmap|latitude", re.IGNORECASE)


def wait_for(runtime, phase, seconds=10):
    for _ in range(int(seconds / 0.05)):
        if runtime.snapshot()["phase"] == phase:
            return True
        threading.Event().wait(0.05)
    return False


def run_approved_case(folder):
    """A case through the browser path: help asked, the contact approves (dry-run call)."""
    estimator = SettableEstimator(150)
    path = Path(folder) / "h.sqlite3"
    runtime = runtime_with(EventLog(path), estimator, folder)
    feed(runtime, estimator, [(60, 150)])
    assert wait_for(runtime, "wearer_check")
    runtime.respond_wearer("need_help")
    assert wait_for(runtime, "approval")
    approval_on_page = runtime.snapshot()["prompt"]
    approval_sent = runtime._prompt
    runtime.respond_approval(True, 0)
    assert wait_until_done(runtime) == "complete"
    return runtime, path, approval_on_page, approval_sent


class PageTextTests(unittest.TestCase):
    def test_approval_and_call_texts_on_the_page_are_the_texts_sent(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _, approval_on_page, approval_sent = run_approved_case(folder)
            self.assertEqual(approval_on_page, approval_sent)
            self.assertTrue(COORDINATES.search(approval_on_page))  # the coordinates are shown again
            result = runtime.snapshot()["result"]
            self.assertEqual(result["outcome"], "hospital_called")
            self.assertEqual(result["call_script"], runtime.caller.calls[-1][1])
            self.assertTrue(COORDINATES.search(result["call_script"]))

    def test_the_event_log_never_stores_the_location(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, path, _, _ = run_approved_case(folder)
            connection = sqlite3.connect(path)
            try:
                everything = json.dumps(connection.execute("SELECT * FROM events").fetchall())
            finally:
                connection.close()
            for private in ("32.55", "35.84", "openstreetmap"):
                self.assertNotIn(private, everything)


class PageSourceTests(unittest.TestCase):
    def test_the_watch_shows_the_position_without_a_sending_status(self):
        script = (ROOT / "smartwatch_simulator" / "script.js").read_text(encoding="utf-8")
        page = (ROOT / "smartwatch_simulator" / "index.html").read_text(encoding="utf-8")
        self.assertIn("${location.lat.toFixed(4)}, ${location.lon.toFixed(4)}", script)
        self.assertIn('"Live GPS"', script)
        for text in (script, page):
            for removed in ("الإرسال لجهة الاتصال", "الإرسال: متوقف", "shareStatus", "يُشارك بموافقتك فقط"):
                self.assertNotIn(removed, text)
        # the consent box itself still works: it is sent to the server and follows its answer
        self.assertIn('postJson("/api/share-location", { share })', script)
        self.assertIn('id="shareLocation"', page)

    def test_the_custom_case_has_a_short_line_and_the_details_folded(self):
        page = (ROOT / "smartwatch_simulator" / "index.html").read_text(encoding="utf-8")
        line = page.index("أدخل النبض واختر الحركة، وستتصرف الساعة كأنه نبضك.")
        folded = re.search(r'<details id="customHow"([^>]*)>\s*<summary>كيف تعمل هذه الخانة؟</summary>(.*?)</details>',
                           page, re.DOTALL)
        self.assertIsNotNone(folded)
        self.assertNotIn("open", folded.group(1))  # folded by default
        self.assertLess(line, folded.start())  # the short line is above it
        # the two paragraphs, with their original text, are inside it
        self.assertIn("تولّد الصفحة إشارة اصطناعية بهذا النبض وهذه الحركة وترسلها كل ثانيتين، فتمر في الكاشف "
                      "والنموذج والوكيل كأي حالة أخرى. يبقى النبض كما هو حتى تضغط زراً آخر.", folded.group(2))
        self.assertIn('id="customRange"', folded.group(2))
        self.assertIn("من الموجة تقرأ الساعة بشكل صحيح: من 50 إلى 220 وأنت ساكن", folded.group(2))


class RepeatedEventTests(unittest.TestCase):
    def test_every_event_is_still_saved(self):
        """The repeats are joined on the page only; the log itself keeps every event."""
        with tempfile.TemporaryDirectory() as folder:
            log = EventLog(Path(folder) / "history.sqlite3")
            note = "recovery after exercise, pulse coming down within limits: not asked"
            for hr in (150, 148, 147):
                log.add("recovery", note, hr, START)
            self.assertEqual([e["hr_bpm"] for e in log.recent()["events"]], [147.0, 148.0, 150.0])

    def test_the_page_joins_identical_lines_in_a_row(self):
        script = (ROOT / "smartwatch_simulator" / "script.js").read_text(encoding="utf-8")
        self.assertIn("last.event.kind === event.kind && last.event.detail === event.detail", script)
        self.assertIn("count > 1 ? ` ×${count}` : \"\"", script)


if __name__ == "__main__":
    unittest.main()
