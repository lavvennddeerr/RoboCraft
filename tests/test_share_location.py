"""The wearer's consent to put a map link in the contact's ntfy alert."""
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from ai_agent.live_tools import CONFIGURED_LOCATION_NOTE, ContactAlertSender, location_line
from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.models import Contact, Location, ToolError
from ai_agent.ntfy_approval import without_location
from ai_agent.settings import Settings
from ai_agent.simulator import SimulatorRuntime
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
            self.assertEqual(sender.shared_location(), location_line(CONFIGURED))  # configured position
            runtime.share_location(False)
            self.assertIsNone(sender.shared_location())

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

    def test_only_true_or_false(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime, _ = self.runtime(folder)
            for bad in ("yes", 1, None):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    runtime.share_location(bad)


if __name__ == "__main__":
    unittest.main()
