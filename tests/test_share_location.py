"""The wearer's consent to put a map link in the contact's ntfy alert."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from ai_agent.live_tools import CONFIGURED_LOCATION_NOTE, ContactAlertSender, location_line
from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.models import Contact, Location, ToolError
from ai_agent.ntfy_approval import without_location
from ai_agent.settings import Settings
from ai_agent.simulator import CONSENT_PATH, SimulatorRuntime, read_consent, save_consent
from ai_agent.tools import DryRunCaller
from data_processing.synthetic import make_window

CONTACT = Contact("Mother", "+962790000001")
TEXT = "TEST alert: heart rate 150 BPM for 30 s.\nLocation: 32.5556, 35.8469\nTime: 10:00 UTC"
FOOTER = "\n\nApprove or refuse the hospital call: https://ntfy.sh/test-topic"
CONFIGURED = Location(32.5556, 35.8469, "simulated")
BROWSER = Location(31.95221, 35.91048, "browser_gps")


class FakeNtfy:
    """Records what would be sent; nothing leaves the computer."""

    url = "https://ntfy.sh/test-topic"

    def __init__(self):
        self.messages = []

    def send(self, contact, text):
        self.messages.append(text)
        return "id1"


class FailingSms:
    def send(self, contact, text):
        raise ToolError("no phone channel")


class FakeEstimator:
    def estimate_features(self, _values):
        return 74.0


class FixedFinder:
    def find(self, location, limit=5):
        return []


class LocationLineTests(unittest.TestCase):
    def test_browser_position_is_a_plain_openstreetmap_link(self):
        line = location_line(BROWSER)
        self.assertIn("https://www.openstreetmap.org/?mlat=31.95221&mlon=35.91048#map=17/31.95221/35.91048", line)
        self.assertNotIn(CONFIGURED_LOCATION_NOTE, line)

    def test_configured_position_says_it_is_not_live(self):
        line = location_line(CONFIGURED)
        self.assertIn("mlat=32.55560&mlon=35.84690", line)
        self.assertIn("موقع محدد مسبقاً، وليس مباشراً", line)


class ContactAlertTests(unittest.TestCase):
    def sender(self, shared):
        ntfy = FakeNtfy()
        return ContactAlertSender(ntfy=ntfy, footer=FOOTER, shared_location=shared), ntfy

    def test_not_ticked_the_alert_is_exactly_as_before(self):
        for shared in (None, lambda: None):
            with self.subTest(shared=shared):
                sender, ntfy = self.sender(shared)
                sender.send(CONTACT, TEXT)
                self.assertEqual(ntfy.messages, [without_location(TEXT) + FOOTER])
                self.assertNotIn("openstreetmap", ntfy.messages[0])

    def test_ticked_the_link_is_added_before_the_approval_link(self):
        sender, ntfy = self.sender(lambda: location_line(BROWSER))
        sender.send(CONTACT, TEXT)
        self.assertEqual(ntfy.messages, [without_location(TEXT) + "\n\n" + location_line(BROWSER) + FOOTER])
        self.assertNotIn("32.5556, 35.8469", ntfy.messages[0])  # the old coordinates stay removed

    def test_the_link_only_goes_by_ntfy_when_no_phone_channel_worked(self):
        ntfy = FakeNtfy()
        sender = ContactAlertSender(sms=FailingSms(), ntfy=ntfy, shared_location=lambda: location_line(BROWSER))
        sender.send(CONTACT, TEXT)
        self.assertIn("openstreetmap", ntfy.messages[0])


class RuntimeConsentTests(unittest.TestCase):
    def runtime(self, folder):
        sender = ContactAlertSender(ntfy=FakeNtfy(), footer=FOOTER)
        runtime = SimulatorRuntime(
            Settings(location=CONFIGURED), FakeEstimator(), FixedFinder(), sender, DryRunCaller(),
            log_path=Path(folder) / "cases.jsonl", assistant=TriageAssistant(LLMConfig(), lambda *_: None),
        )
        return runtime, sender

    def test_off_at_start_and_on_only_when_ticked(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, sender = self.runtime(folder)
            self.assertFalse(runtime.snapshot()["share_location"])
            self.assertIsNone(sender.shared_location())  # not ticked: nothing added
            runtime.share_location(True)
            self.assertTrue(runtime.snapshot()["share_location"])
            # ticked, but no live position yet: no fixed position is ever used instead
            self.assertIsNone(sender.shared_location())
            self.assertIsNone(runtime.snapshot()["location"])
            stamp = datetime.now(timezone.utc).isoformat()
            runtime.process_window(make_window(72, 0.01, timestamp=stamp), BROWSER)
            self.assertEqual(sender.shared_location(), location_line(BROWSER))
            runtime.share_location(False)
            self.assertIsNone(sender.shared_location())

    def test_approval_request_location_line(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _ = self.runtime(folder)
            self.assertIn("not available", runtime._approval_location_text())  # no GPS yet
            stamp = datetime.now(timezone.utc).isoformat()
            runtime.process_window(make_window(72, 0.01, timestamp=stamp), BROWSER)
            self.assertIn("not shared", runtime._approval_location_text())  # GPS, no consent
            runtime.share_location(True)
            self.assertEqual(runtime._approval_location_text(), location_line(BROWSER))

    def test_a_configured_or_simulated_position_is_never_used(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _ = self.runtime(folder)
            stamp = datetime.now(timezone.utc).isoformat()
            runtime.process_window(make_window(72, 0.01, timestamp=stamp), CONFIGURED)
            self.assertIsNone(runtime._get_location())
            self.assertNotIn("fallback_location", runtime.snapshot())

    def test_uses_the_same_position_as_the_hospital_search(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, sender = self.runtime(folder)
            runtime.share_location(True)
            stamp = datetime.now(timezone.utc).isoformat()
            runtime.process_window(make_window(72, 0.01, timestamp=stamp), BROWSER)
            self.assertEqual(runtime._get_location(), BROWSER)  # what the hospital search reads
            line = sender.shared_location()
            self.assertEqual(line, location_line(BROWSER))
            self.assertNotIn(CONFIGURED_LOCATION_NOTE, line)

    def test_the_choice_survives_a_restart_and_only_the_choice_is_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "logs" / "location_consent.json"
            make = lambda: SimulatorRuntime(  # noqa: E731
                Settings(location=CONFIGURED), FakeEstimator(), FixedFinder(),
                ContactAlertSender(ntfy=FakeNtfy()), DryRunCaller(), log_path=Path(folder) / "c.jsonl",
                assistant=TriageAssistant(LLMConfig(), lambda *_: None), consent_path=path,
            )
            first = make()
            self.assertFalse(first.snapshot()["share_location"])  # nothing saved yet: the step shows
            first.share_location(True)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"share_location": True})
            self.assertNotIn("32.55", path.read_text(encoding="utf-8"))  # never the position
            self.assertTrue(make().snapshot()["share_location"])  # after a restart: still on
            make().share_location(False)  # turned off from the box
            self.assertFalse(make().snapshot()["share_location"])

    def test_a_broken_or_missing_file_means_no(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "consent.json"
            self.assertFalse(read_consent(path))
            for text in ("not json", "[]", '{"share_location": "yes"}'):
                path.write_text(text, encoding="utf-8")
                self.assertFalse(read_consent(path))
            self.assertFalse(read_consent(None))

    def test_a_failed_save_does_not_stop_the_watch(self):
        with tempfile.TemporaryDirectory() as folder:
            blocker = Path(folder) / "file"
            blocker.write_text("x", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                save_consent(blocker / "consent.json", True)  # its folder is a file: cannot save

    def test_the_saved_choice_is_ignored_by_git(self):
        root = Path(__file__).resolve().parents[1]
        ignored = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(CONSENT_PATH.relative_to(root).as_posix(), ignored)

    def test_only_true_or_false(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _ = self.runtime(folder)
            for bad in ("yes", 1, None):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    runtime.share_location(bad)


if __name__ == "__main__":
    unittest.main()
