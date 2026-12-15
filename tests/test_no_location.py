"""Without the browser's live position there is no fixed fallback: no hospital is searched."""
import tempfile
import threading
import unittest
from datetime import timedelta

from ai_agent.history import EventLog
from ai_agent.models import Contact
from ai_agent.tools import build_sms
from data_processing.synthetic import make_window
from tests.test_history import START, SettableEstimator, runtime_with, wait_until_done


def wait_for(runtime, phase, seconds=10):
    for _ in range(int(seconds / 0.05)):
        if runtime.snapshot()["phase"] == phase:
            return True
        threading.Event().wait(0.05)
    return False


class NoLocationTests(unittest.TestCase):
    def test_without_live_location_no_hospital_is_searched_but_contacts_are_told(self):
        with tempfile.TemporaryDirectory() as folder:
            estimator = SettableEstimator(150)
            runtime = runtime_with(EventLog(None), estimator, folder,
                                   contacts=(Contact("Test contact", "+962790000000"),))
            searched = []
            runtime.finder.find = lambda location, limit=5: searched.append(location) or []
            for t in range(0, 60, 2):  # windows with no location, as when GPS is off
                runtime.process_window(
                    make_window(150, 0.01, seed=t, timestamp=(START + timedelta(seconds=t)).isoformat())
                )
            self.assertTrue(wait_for(runtime, "wearer_check"))
            self.assertIsNone(runtime.snapshot()["location"])
            runtime.respond_wearer("need_help")
            self.assertEqual(wait_until_done(runtime), "complete")
            result = runtime.snapshot()["result"]
            self.assertEqual(result["outcome"], "no_hospital_found")
            self.assertEqual(searched, [])  # the map was never asked with a made-up position
            self.assertEqual(len(runtime.sms.sent), 1)  # the contact is still told
            self.assertIn("Location: not available", runtime.sms.sent[0][1])

    def test_sms_says_the_location_is_not_available(self):
        text = build_sms("Sara", "high pulse", "10:00 UTC", None, True)
        self.assertIn("Location: not available", text)
        self.assertNotIn("openstreetmap", text)


if __name__ == "__main__":
    unittest.main()
