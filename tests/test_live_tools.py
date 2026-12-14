import queue
import threading
import time
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

from ai_agent import interaction
from ai_agent.approval import issue_token
from ai_agent.live_tools import NtfyNotifier, RetryingFinder, TwilioTestCaller
from ai_agent.models import Contact, ToolError
from ai_agent.tools import SampleHospitalFinder

HERE = SimpleNamespace(lat=32.5556, lon=35.8469)
CONTACT = Contact("Demo contact", "+962790000000")
ENV = {
    "TWILIO_ACCOUNT_SID": "test-sid",
    "TWILIO_AUTH_TOKEN": "test-token",
    "TWILIO_FROM_NUMBER": "+15005550006",
    "HOSPITAL_TEST_NUMBER": "+962790000001",
}


class FlakyFinder:
    def __init__(self, failures):
        self.failures, self.asked = failures, 0

    def find(self, location, limit=5):
        self.asked += 1
        if self.asked <= self.failures:
            raise ToolError("busy")
        return SampleHospitalFinder().find(location, limit)


class RetryingFinderTests(unittest.TestCase):
    def test_retries_then_reuses_the_answer(self):
        inner = FlakyFinder(failures=2)
        finder = RetryingFinder(inner, sleep=lambda s: None)
        first = finder.find(HERE)
        self.assertEqual(finder.find(HERE), first)
        self.assertEqual(inner.asked, 3)

    def test_reports_the_failure_when_every_try_fails(self):
        inner = FlakyFinder(failures=99)
        with self.assertRaises(ToolError):
            RetryingFinder(inner, sleep=lambda s: None).find(HERE)
        self.assertEqual(inner.asked, 3)


class NtfyTests(unittest.TestCase):
    def test_publishes_to_the_topic(self):
        posts = []

        def post(url, body, headers):
            posts.append((url, body))
            return b'{"id": "abc"}'

        self.assertEqual(NtfyNotifier("t1", post).send(CONTACT, "TEST"), "abc")
        self.assertEqual(posts, [("https://ntfy.sh/t1", b"TEST")])

    def test_no_internet_is_a_tool_error(self):
        def post(url, body, headers):
            raise OSError("offline")

        with self.assertRaises(ToolError):
            NtfyNotifier("t1", post).send(CONTACT, "TEST")


class TwilioTestCallerTests(unittest.TestCase):
    def setUp(self):
        self.client = mock.Mock()
        self.client.calls.create.return_value = SimpleNamespace(sid="CA-test")
        self.caller = TwilioTestCaller(ENV, self.client)
        self.first, self.second = SampleHospitalFinder().find(HERE, 2)

    def test_dials_the_team_phone_only(self):
        token = issue_token(self.first, datetime.now(timezone.utc))
        self.caller.call(self.first, "hello <test>", token)
        sent = self.client.calls.create.call_args.kwargs
        self.assertEqual(sent["to"], ENV["HOSPITAL_TEST_NUMBER"])
        self.assertIn("hello &lt;test&gt;", sent["twiml"])

    def test_paid_mode_sends_our_script_and_no_template(self):
        token = issue_token(self.first, datetime.now(timezone.utc))
        self.caller.call(self.first, "hello", token)
        sent = self.client.calls.create.call_args.kwargs
        self.assertFalse(self.caller.trial)
        self.assertIn("twiml", sent)
        self.assertNotIn("url", sent)

    def test_trial_mode_uses_only_the_twilio_template(self):
        from ai_agent.live_tools import TRIAL_VOICE_TEMPLATE_URL

        caller = TwilioTestCaller({**ENV, "TWILIO_TRIAL_MODE": "true"}, self.client)
        token = issue_token(self.first, datetime.now(timezone.utc))
        self.assertEqual(caller.call(self.first, "hello <test>", token), "CA-test")
        sent = self.client.calls.create.call_args.kwargs
        self.assertTrue(caller.trial)
        self.assertEqual(sent["url"], TRIAL_VOICE_TEMPLATE_URL)
        self.assertEqual(
            TRIAL_VOICE_TEMPLATE_URL,
            "https://webhooks.twilio.com/v1/Voice/Template/voice_text_to_speech",
        )
        self.assertNotIn("twiml", sent)  # a trial refuses inline TwiML
        self.assertEqual(sent["to"], ENV["HOSPITAL_TEST_NUMBER"])
        self.assertEqual(caller.calls, [(self.first, "hello <test>")])  # our script is still kept

    def test_trial_mode_still_needs_the_approval_for_this_hospital(self):
        caller = TwilioTestCaller({**ENV, "TWILIO_TRIAL_MODE": "true"}, self.client)
        token = issue_token(self.first, datetime.now(timezone.utc))
        with self.assertRaises(Exception):
            caller.call(self.second, "hello", token)
        with self.assertRaises(Exception):
            caller.call(self.first, "hello", object())  # no real approval token
        self.client.calls.create.assert_not_called()

    @staticmethod
    def twilio_error(code):
        error = Exception(f"Twilio error {code}")
        error.code = code
        return error

    def test_trial_retries_once_without_from_when_twilio_refuses_from(self):
        from twilio.base import values

        self.client.calls.create.side_effect = [self.twilio_error(21210), SimpleNamespace(sid="CA-2")]
        caller = TwilioTestCaller({**ENV, "TWILIO_TRIAL_MODE": "true"}, self.client)
        token = issue_token(self.first, datetime.now(timezone.utc))
        self.assertEqual(caller.call(self.first, "hello", token), "CA-2")
        first, second = (c.kwargs for c in self.client.calls.create.call_args_list)
        self.assertEqual(first["from_"], ENV["TWILIO_FROM_NUMBER"])
        self.assertIs(second["from_"], values.unset)  # From left out of the second request
        self.assertEqual(second["to"], ENV["HOSPITAL_TEST_NUMBER"])
        self.assertNotIn("twiml", second)

    def test_trial_does_not_retry_for_other_errors(self):
        self.client.calls.create.side_effect = self.twilio_error(21219)  # "To" not verified
        caller = TwilioTestCaller({**ENV, "TWILIO_TRIAL_MODE": "true"}, self.client)
        token = issue_token(self.first, datetime.now(timezone.utc))
        with self.assertRaises(ToolError) as raised:
            caller.call(self.first, "hello", token)
        self.assertIn("code 21219", str(raised.exception))
        self.assertEqual(self.client.calls.create.call_count, 1)

    def test_paid_mode_never_retries_without_from(self):
        self.client.calls.create.side_effect = self.twilio_error(21210)
        token = issue_token(self.first, datetime.now(timezone.utc))
        with self.assertRaises(ToolError):
            self.caller.call(self.first, "hello", token)
        self.assertEqual(self.client.calls.create.call_count, 1)

    def test_a_second_from_refusal_is_reported_and_not_retried_again(self):
        self.client.calls.create.side_effect = [self.twilio_error(21210), self.twilio_error(21212)]
        caller = TwilioTestCaller({**ENV, "TWILIO_TRIAL_MODE": "true"}, self.client)
        token = issue_token(self.first, datetime.now(timezone.utc))
        with self.assertRaises(ToolError) as raised:
            caller.call(self.first, "hello", token)
        self.assertIn("code 21212", str(raised.exception))
        self.assertNotIn(ENV["HOSPITAL_TEST_NUMBER"], str(raised.exception))
        self.assertEqual(self.client.calls.create.call_count, 2)

    def test_trial_mode_is_off_unless_set_to_true(self):
        for value in ("", "false", "1", "yes"):
            with self.subTest(value=value):
                caller = TwilioTestCaller({**ENV, "TWILIO_TRIAL_MODE": value}, self.client)
                self.assertFalse(caller.trial)

    def test_approval_for_another_hospital_places_no_call(self):
        token = issue_token(self.first, datetime.now(timezone.utc))
        with self.assertRaises(Exception):
            self.caller.call(self.second, "hello", token)
        self.client.calls.create.assert_not_called()


class TimedInputTests(unittest.TestCase):
    def setUp(self):
        interaction._reader = None
        self.typed = queue.Queue()
        for patcher in (mock.patch("builtins.input", lambda *a: self.typed.get()), mock.patch("builtins.print")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_timed_out_question_does_not_swallow_the_next_answer(self):
        self.assertIsNone(interaction._timed_input("> ", 0.05))
        threading.Timer(0.1, self.typed.put, args=("1",)).start()
        self.assertEqual(interaction._timed_input("> ", 2), "1")

    def test_a_late_line_never_answers_the_next_question(self):
        self.assertIsNone(interaction._timed_input("> ", 0.05))
        self.typed.put("1")
        time.sleep(0.1)
        self.assertIsNone(interaction._timed_input("> ", 0.05))
        self.typed.put("")  # release the waiting reader


if __name__ == "__main__":
    unittest.main()
