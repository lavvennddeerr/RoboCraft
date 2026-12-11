import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

from ai_agent.approval import issue_token
from ai_agent.live_tools import FallbackFinder, NominatimFinder
from ai_agent.models import ToolError
from ai_agent.ntfy_approval import NtfyApproval, NtfyHospitalAlert
from ai_agent.tools import SampleHospitalFinder

HERE = SimpleNamespace(lat=32.5556, lon=35.8469)


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.hospitals = SampleHospitalFinder().find(HERE)
        self.sent, self.now = [], 0.0
        patcher = mock.patch("builtins.print")
        patcher.start()
        self.addCleanup(patcher.stop)

    def ask(self, *presses):
        def get(url):
            return "\n".join(json.dumps({"event": "message", "message": p}) for p in presses).encode()

        def sleep(seconds):
            self.now += seconds

        interaction = NtfyApproval(
            "t1", post=lambda url, body, headers: self.sent.append(json.loads(body)),
            get=get, clock=lambda: self.now, sleep=sleep,
        )
        return interaction.ask_approval("Approve?", self.hospitals, 30)

    def test_a_contact_chooses_the_second_hospital(self):
        answer = self.ask("1")
        self.assertEqual((answer.approved, answer.hospital), (True, self.hospitals[1]))
        self.assertEqual(len(self.sent[0]["actions"]), 3)

    def test_a_contact_refuses(self):
        self.assertFalse(self.ask("no").approved)

    def test_nothing_or_nonsense_approves_nothing(self):
        self.assertIsNone(self.ask("7", "yes please"))


class HospitalAlertTests(unittest.TestCase):
    def test_needs_the_right_approval(self):
        sent = []
        alert = NtfyHospitalAlert("t1", post=lambda url, body, headers: sent.append(json.loads(body)))
        first, second = SampleHospitalFinder().find(HERE, 2)
        token = issue_token(first, datetime.now(timezone.utc))
        with self.assertRaises(Exception):
            alert.call(second, "script", token)
        self.assertEqual(sent, [])
        alert.call(first, "script", token)
        self.assertEqual(sent[0]["topic"], "t1-hospital")


class SecondMapServiceTests(unittest.TestCase):
    ROWS = [
        {"type": "hospital", "name": "Far", "lat": "32.60", "lon": "35.85", "extratags": None},
        {"type": "clinic", "name": "Clinic", "lat": "32.556", "lon": "35.847"},
        {"type": "hospital", "name": "Near", "lat": "32.556", "lon": "35.848", "extratags": {"emergency": "yes"}},
    ]

    def test_hospitals_nearest_first(self):
        found = NominatimFinder(get=lambda url: json.dumps(self.ROWS).encode()).find(HERE)
        self.assertEqual([h.name for h in found], ["Near", "Far"])

    def test_used_when_the_first_service_fails(self):
        def busy(url):
            raise OSError("busy")

        second = NominatimFinder(get=lambda url: json.dumps(self.ROWS).encode())
        self.assertEqual(FallbackFinder((NominatimFinder(get=busy), second)).find(HERE)[0].name, "Near")
        with self.assertRaises(ToolError):
            FallbackFinder((NominatimFinder(get=busy),)).find(HERE)


if __name__ == "__main__":
    unittest.main()
