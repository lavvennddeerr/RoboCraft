"""The emergency contact (not the wearer) is told by SMS / ntfy and approves on their phone."""

import json
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_agent.detector import DetectorConfig, EmergencyDetector
from ai_agent.live_tools import ContactAlertSender, TwilioVoiceAlert, spoken_alert
from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.models import Contact, Hospital, Location, ToolError
from ai_agent.ntfy_approval import NtfyApprovalRequest, without_location
from ai_agent.settings import Settings
from ai_agent.simulator import SimulatorRuntime, build_contact_channels
from ai_agent.tools import DryRunCaller, DryRunSmsSender
from data_processing.synthetic import make_window

HOSPITALS = [
    Hospital(f"Hospital {n}", 32.55 + n / 100, 35.85, float(n), emergency=True) for n in range(1, 7)
]
TWILIO = {
    "TWILIO_ACCOUNT_SID": "AC-test",
    "TWILIO_AUTH_TOKEN": "token",
    "TWILIO_FROM_NUMBER": "+15550000000",
}
TEXT = (
    "Possible resting heart-rate alert.\n"
    "Location: 31.95000, 35.91000 (browser_gps); "
    "https://www.openstreetmap.org/?mlat=31.95000&mlon=35.91000\n"
    "Nearest listed hospital: Hospital 1"
)


class FakeSms:
    def __init__(self, fail=False):
        self.fail, self.sent = fail, []

    def send(self, contact, text):
        if self.fail:
            raise ToolError("SMS failed (TwilioRestException, code 21408)")
        self.sent.append((contact, text))
        return "SM123"


class FakeNtfy:
    def __init__(self, topic=None):
        self.topic = topic or "random-topic"
        self.sent = []

    @property
    def url(self):
        return f"https://ntfy.sh/{self.topic}"

    def send(self, contact, text):
        self.sent.append(text)
        return "n1"


class BuildChannelsTests(unittest.TestCase):
    def test_nothing_configured_is_a_dry_run_with_browser_approval(self):
        settings, sender, approval, notes = build_contact_channels(Settings(), {})
        self.assertIsInstance(sender, DryRunSmsSender)
        self.assertIsNone(approval)
        self.assertEqual(settings.contacts, ())

    def test_test_phone_number_becomes_the_contact_and_gets_sms(self):
        env = {**TWILIO, "TEST_PHONE_NUMBER": "+962790000123", "TWILIO_VOICE_ALERTS": "true"}
        settings, sender, approval, notes = build_contact_channels(
            Settings(), env, sms_factory=lambda _env: FakeSms(), ntfy_factory=FakeNtfy,
            voice_factory=lambda _env: FakeSms(),
        )
        self.assertEqual(settings.contacts, (Contact("Emergency contact", "+962790000123"),))
        self.assertIsInstance(sender, ContactAlertSender)
        self.assertEqual(sender.channels, "SMS + call + ntfy")
        self.assertIsNotNone(approval)
        self.assertEqual(settings.approval_seconds, 120.0)  # time to answer on a phone
        self.assertEqual(notes, [])

    def test_sms_only_unless_voice_alerts_are_turned_on(self):
        env = {**TWILIO, "TEST_PHONE_NUMBER": "+962790000123"}
        _, sender, _, _ = build_contact_channels(
            Settings(), env, sms_factory=lambda _env: FakeSms(), ntfy_factory=FakeNtfy,
            voice_factory=lambda _env: self.fail("no call on a trial setup"),
        )
        self.assertEqual(sender.channels, "SMS + ntfy")

    def test_explicit_approval_time_is_kept(self):
        env = {**TWILIO, "TEST_PHONE_NUMBER": "+962790000123", "APPROVAL_SECONDS": "45"}
        settings, *_ = build_contact_channels(
            Settings(approval_seconds=45), env,
            sms_factory=lambda _env: FakeSms(), ntfy_factory=FakeNtfy,
        )
        self.assertEqual(settings.approval_seconds, 45)

    def test_ntfy_topic_alone_gives_ntfy_only(self):
        settings, sender, approval, _ = build_contact_channels(
            Settings(), {"NTFY_TOPIC": "my-topic"}, ntfy_factory=FakeNtfy
        )
        self.assertEqual(sender.channels, "ntfy")
        self.assertEqual(approval.topic, "my-topic")

    def test_bad_test_number_is_reported_not_fatal(self):
        env = {**TWILIO, "TEST_PHONE_NUMBER": "0790000123"}
        _, sender, _, notes = build_contact_channels(
            Settings(), env, sms_factory=lambda _env: FakeSms(), ntfy_factory=FakeNtfy
        )
        self.assertIsInstance(sender, DryRunSmsSender)
        self.assertIn("TEST_PHONE_NUMBER", notes[0])


class ContactAlertSenderTests(unittest.TestCase):
    CONTACT = Contact("Emergency contact", "+962790000123")

    def test_sms_first_with_location_and_approval_link(self):
        sms, ntfy = FakeSms(), FakeNtfy()
        sender = ContactAlertSender(sms, ntfy, footer="\nApprove: https://ntfy.sh/t")
        self.assertEqual(sender.send(self.CONTACT, TEXT), "sms:SM123")
        self.assertIn("31.95000", sms.sent[0][1])
        self.assertIn("Approve: https://ntfy.sh/t", sms.sent[0][1])
        self.assertEqual(ntfy.sent, [])

    def test_ntfy_backup_when_sms_fails_without_the_location(self):
        ntfy = FakeNtfy()
        sender = ContactAlertSender(FakeSms(fail=True), ntfy)
        self.assertEqual(sender.send(self.CONTACT, TEXT), "ntfy:n1")
        self.assertNotIn("31.95", ntfy.sent[0])
        self.assertNotIn("openstreetmap", ntfy.sent[0])
        self.assertIn("Nearest listed hospital", ntfy.sent[0])

    def test_sms_and_call_are_both_used_and_ntfy_is_not(self):
        sms, call, ntfy = FakeSms(), FakeSms(), FakeNtfy()
        sender = ContactAlertSender(sms, ntfy, footer="\nApprove: link", voice=call)
        self.assertEqual(sender.send(self.CONTACT, TEXT), "sms:SM123, call:SM123")
        self.assertEqual(len(sms.sent), 1)
        self.assertEqual(len(call.sent), 1)
        self.assertNotIn("Approve: link", call.sent[0][1])  # the call does not read the link
        self.assertEqual(ntfy.sent, [])

    def test_call_alone_is_enough_when_sms_fails(self):
        ntfy = FakeNtfy()
        sender = ContactAlertSender(FakeSms(fail=True), ntfy, voice=FakeSms())
        self.assertEqual(sender.send(self.CONTACT, TEXT), "call:SM123")
        self.assertEqual(ntfy.sent, [])

    def test_ntfy_only_when_every_phone_channel_fails(self):
        ntfy = FakeNtfy()
        sender = ContactAlertSender(FakeSms(fail=True), ntfy, voice=FakeSms(fail=True))
        self.assertEqual(sender.send(self.CONTACT, TEXT), "ntfy:n1")

    def test_both_failing_raises_a_tool_error(self):
        class BrokenNtfy(FakeNtfy):
            def send(self, contact, text):
                raise ToolError("ntfy notification failed (URLError)")

        with self.assertRaises(ToolError):
            ContactAlertSender(FakeSms(fail=True), BrokenNtfy()).send(self.CONTACT, TEXT)


class VoiceAlertTests(unittest.TestCase):
    def test_spoken_text_has_no_links_or_coordinates(self):
        spoken = spoken_alert(TEXT + "\n\nApprove or refuse the hospital call: https://ntfy.sh/t")
        self.assertNotIn("http", spoken)
        self.assertNotIn("31.95", spoken)
        self.assertIn("Nearest listed hospital: Hospital 1", spoken)
        self.assertIn("approve or refuse the hospital call", spoken)

    def test_call_reads_the_alert_and_hides_the_number_on_failure(self):
        class Calls:
            def __init__(self, fail):
                self.fail, self.made = fail, []

            def create(self, **kwargs):
                if self.fail:
                    raise RuntimeError("cannot call +962790000123")
                self.made.append(kwargs)
                return type("Call", (), {"sid": "CA1"})()

        class Client:
            def __init__(self, fail):
                self.calls = Calls(fail)

        contact = Contact("Emergency contact", "+962790000123")
        client = Client(fail=False)
        self.assertEqual(TwilioVoiceAlert(TWILIO, client=client).send(contact, TEXT), "CA1")
        self.assertEqual(client.calls.made[0]["to"], "+962790000123")
        self.assertIn("<Say", client.calls.made[0]["twiml"])
        with self.assertRaises(ToolError) as caught:
            TwilioVoiceAlert(TWILIO, client=Client(fail=True)).send(contact, TEXT)
        self.assertNotIn("790000123", str(caught.exception))


class NtfyApprovalRequestTests(unittest.TestCase):
    def test_one_notification_per_hospital_plus_summary(self):
        posts, gaps = [], []
        request = NtfyApprovalRequest(
            "topic", post=lambda url, body, headers: posts.append(json.loads(body)) or b"{}",
            sleep=gaps.append,
        )
        request.publish(TEXT, HOSPITALS, "Wearer's location: not available (location is turned off).")
        self.assertEqual(len(posts), 6)  # 5 hospitals (the maximum) + the summary
        self.assertEqual(len(gaps), 5)  # one gap between each two, so ntfy keeps the order
        self.assertEqual(posts[0]["title"], "Hospital 5: Hospital 5")  # sent last-to-first
        self.assertEqual(posts[0]["actions"][0]["body"], "4")
        self.assertIn("✓", posts[0]["actions"][0]["label"])
        self.assertEqual(posts[-1]["actions"][0]["body"], "no")
        self.assertNotIn("31.95", posts[-1]["message"])
        self.assertIn("Wearer's location: not available", posts[-1]["message"])
        for number in range(1, 6):  # the summary itself lists the five nearest hospitals
            self.assertIn(f"{number}. Hospital {number} (", posts[-1]["message"])
        self.assertNotIn("Hospital 6", posts[-1]["message"])

    def test_summary_without_hospitals_does_not_point_to_any(self):
        posts = []
        request = NtfyApprovalRequest(
            "topic", post=lambda url, body, headers: posts.append(json.loads(body)) or b"{}",
            sleep=lambda seconds: None,
        )
        request.publish(TEXT, [])
        self.assertEqual(len(posts), 1)
        self.assertIn("No hospital was found", posts[0]["message"])

    def test_poll_returns_the_chosen_hospital_index(self):
        reply_line = json.dumps({"event": "message", "message": "3"}).encode()
        request = NtfyApprovalRequest(
            "topic", post=lambda *a: b"{}", get=lambda url: reply_line, sleep=lambda seconds: None
        )
        self.assertIsNone(request.poll())  # nothing published yet
        request.publish(TEXT, HOSPITALS)
        self.assertEqual(request.poll(), 3)

    def test_without_location_keeps_other_lines(self):
        cleaned = without_location(TEXT)
        self.assertNotIn("Location:", cleaned)
        self.assertIn("Possible resting heart-rate alert.", cleaned)


class FakePhoneApproval:
    """Stands in for the contact's phone: answers with a chosen button after one poll."""

    def __init__(self, answer, fail_publish=False):
        self.answer, self.fail_publish = answer, fail_publish
        self.published, self.confirmed = [], []
        self.url = "https://ntfy.sh/test-topic"

    def publish(self, summary, hospitals, location_text=""):
        if self.fail_publish:
            raise ToolError("ntfy publish failed (URLError)")
        self.published.append((summary, list(hospitals)))
        self.location_texts = getattr(self, "location_texts", []) + [location_text]

    def poll(self):
        return self.answer

    def confirm(self, text):
        self.confirmed.append(text)


class FixedFinder:
    def find(self, location, limit=5):
        return HOSPITALS[:limit]


class FixedEstimator:
    def estimate_features(self, _values):
        return 150.0


class FakeTwilioCalls:
    """Stands in for Twilio's calls API: nothing is dialled."""

    def __init__(self, fail=False):
        self.fail, self.created = fail, []

    def create(self, **kwargs):
        if self.fail:
            raise RuntimeError("trial account refused the call")
        self.created.append(kwargs)
        return type("Call", (), {"sid": "CA-fake"})()


def fake_real_caller(fail=False, trial=False):
    """A TwilioTestCaller (the "real call" path) whose Twilio client is fake."""
    from ai_agent.live_tools import TwilioTestCaller

    client = type("Client", (), {"calls": FakeTwilioCalls(fail)})()
    env = {"TWILIO_ACCOUNT_SID": "AC-fake", "TWILIO_AUTH_TOKEN": "fake",
           "TWILIO_FROM_NUMBER": "+10000000000", "HOSPITAL_TEST_NUMBER": "+962790000999",
           "TWILIO_TRIAL_MODE": "true" if trial else ""}
    return TwilioTestCaller(env, client=client)


class SimulatorPhoneApprovalTests(unittest.TestCase):
    def run_case(self, phone, caller=None):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        caller = caller if caller is not None else DryRunCaller()
        runtime = SimulatorRuntime(
            Settings(countdown_seconds=5, approval_seconds=5),
            FixedEstimator(), FixedFinder(), DryRunSmsSender(), caller,
            detector=EmergencyDetector(DetectorConfig(persist_seconds=2)),
            log_path=Path(folder.name) / "cases.jsonl",
            assistant=TriageAssistant(LLMConfig(), lambda *_a: None),
            phone_approval=phone,
        )
        start = datetime.now(timezone.utc)
        for index in range(2):
            runtime.process_window(
                make_window(150, 0.01, seed=index,
                            timestamp=(start + timedelta(seconds=2 * index)).isoformat()),
                Location(31.95221, 35.91048, "browser_gps"),  # the page's live GPS
            )
        self.wait_for(runtime, "wearer_check")
        runtime.respond_wearer("need_help")
        return runtime, caller

    @staticmethod
    def wait_for(runtime, phase, seconds=5):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            snapshot = runtime.snapshot()
            if snapshot["phase"] == phase:
                return snapshot
            time.sleep(0.01)
        raise AssertionError(f"phase {phase!r} not reached: {runtime.snapshot()['phase']}")

    def test_contact_picks_the_third_hospital_on_the_phone(self):
        phone = FakePhoneApproval(answer=2)
        runtime, caller = self.run_case(phone)
        result = self.wait_for(runtime, "complete")
        self.assertEqual(result["result"]["outcome"], "hospital_called")
        self.assertEqual(result["result"]["hospital"], "Hospital 3")
        self.assertEqual(caller.calls[0][0].name, "Hospital 3")
        self.assertEqual(len(phone.published), 1)
        self.assertIn("Approved: Hospital 3", phone.confirmed[0])
        self.assertIn("dry run", phone.confirmed[0])  # no real call is configured
        self.assertEqual(len(phone.confirmed), 1)  # no call result to report

    def test_with_a_real_call_configured_the_phone_gets_the_call_result(self):
        phone = FakePhoneApproval(answer=1)
        caller = fake_real_caller()
        runtime, _ = self.run_case(phone, caller)
        result = self.wait_for(runtime, "complete")
        self.assertEqual(result["result"]["outcome"], "hospital_called")
        self.assertEqual(len(caller._client.calls.created), 1)  # the fake client was used
        self.assertEqual(len(phone.confirmed), 2)
        self.assertIn("Approved: Hospital 2", phone.confirmed[0])
        self.assertNotIn("dry run", phone.confirmed[0])
        self.assertIn("Call placed", phone.confirmed[1])
        self.assertIn("Hospital 2", phone.confirmed[1])

    def test_a_trial_call_is_shown_as_playing_twilios_message(self):
        from ai_agent.live_tools import TRIAL_VOICE_TEMPLATE_URL

        phone = FakePhoneApproval(answer=0)
        caller = fake_real_caller(trial=True)
        runtime, _ = self.run_case(phone, caller)
        result = self.wait_for(runtime, "complete")
        self.assertEqual(result["result"]["outcome"], "hospital_called")
        self.assertEqual(caller._client.calls.created[0]["url"], TRIAL_VOICE_TEMPLATE_URL)
        self.assertIn("Twilio trial", result["call_mode"])
        self.assertIn("Call placed", phone.confirmed[1])

    def test_a_refused_real_call_is_reported_to_the_phone_as_not_placed(self):
        phone = FakePhoneApproval(answer=0)
        runtime, _ = self.run_case(phone, fake_real_caller(fail=True))
        result = self.wait_for(runtime, "complete")
        self.assertEqual(result["result"]["outcome"], "call_failed")
        self.assertNotIn("dry run", phone.confirmed[0])
        self.assertIn("NOT placed", phone.confirmed[1])
        self.assertIn("RuntimeError", phone.confirmed[1])
        self.assertNotIn("790000999", phone.confirmed[1])  # the number stays masked

    def test_refusing_on_the_phone_sends_no_call_result(self):
        phone = FakePhoneApproval(answer="no")
        caller = fake_real_caller()
        runtime, _ = self.run_case(phone, caller)
        self.wait_for(runtime, "complete")
        self.assertEqual(caller._client.calls.created, [])
        self.assertEqual(phone.confirmed, ["Refused. No call will be made."])

    def test_contact_refuses_on_the_phone(self):
        runtime, caller = self.run_case(FakePhoneApproval(answer="no"))
        result = self.wait_for(runtime, "complete")
        self.assertEqual(result["result"]["outcome"], "not_approved")
        self.assertEqual(caller.calls, [])

    def test_wearer_page_cannot_approve_while_the_phone_decides(self):
        runtime, _ = self.run_case(FakePhoneApproval(answer=None))
        snapshot = self.wait_for(runtime, "approval")
        self.assertEqual(snapshot["approval_channel"], "phone")
        with self.assertRaises(RuntimeError):
            runtime.respond_approval(True, 0)

    def test_browser_takes_over_when_the_phone_cannot_be_reached(self):
        runtime, _ = self.run_case(FakePhoneApproval(answer=None, fail_publish=True))
        self.wait_for(runtime, "approval")
        deadline = time.monotonic() + 3
        while runtime.snapshot()["approval_channel"] != "browser" and time.monotonic() < deadline:
            time.sleep(0.01)
        snapshot = runtime.snapshot()
        self.assertEqual(snapshot["approval_channel"], "browser")
        self.assertIn("could not be sent", snapshot["approval_warning"])
        runtime.respond_approval(True, 1)
        self.assertEqual(self.wait_for(runtime, "complete")["result"]["hospital"], "Hospital 2")


class PaidTwilioTests(unittest.TestCase):
    def test_hospital_stand_in_is_called_only_with_a_valid_test_number(self):
        from ai_agent.simulator import build_hospital_caller

        caller, notes = build_hospital_caller({})
        self.assertIsInstance(caller, DryRunCaller)
        caller, notes = build_hospital_caller({"HOSPITAL_TEST_NUMBER": "0790000000"})
        self.assertIsInstance(caller, DryRunCaller)
        self.assertIn("HOSPITAL_TEST_NUMBER", notes[0])
        made = []
        caller, notes = build_hospital_caller(
            {"HOSPITAL_TEST_NUMBER": "+962790000999"}, factory=lambda env: made.append(env) or "real"
        )
        self.assertEqual(caller, "real")
        self.assertEqual(notes, [])

    def test_sms_text_uses_plain_characters(self):
        from ai_agent.live_tools import sms_safe

        sms = FakeSms()
        ContactAlertSender(sms).send(Contact("C", "+962790000123"), "TEST ONLY — 82 → 91, 60–90 BPM")
        self.assertEqual(sms.sent[0][1], "TEST ONLY - 82 -> 91, 60-90 BPM")
        self.assertTrue(sms_safe("→–—").isascii())

    def test_hospital_call_does_not_read_links(self):
        from ai_agent.approval import issue_token
        from ai_agent.live_tools import TwilioTestCaller

        class Calls:
            made = []

            def create(self, **kwargs):
                self.made.append(kwargs)
                return type("Call", (), {"sid": "CA9"})()

        client = type("Client", (), {"calls": Calls()})()
        env = {**TWILIO, "HOSPITAL_TEST_NUMBER": "+962790000999"}
        hospital = HOSPITALS[0]
        TwilioTestCaller(env, client=client).call(
            hospital, "Go to https://www.openstreetmap.org/x now", issue_token(hospital, datetime.now(timezone.utc))
        )
        self.assertNotIn("http", client.calls.made[0]["twiml"])
        self.assertEqual(client.calls.made[0]["to"], "+962790000999")

    def test_check_twilio_reports_problems_without_sending(self):
        from types import SimpleNamespace

        from ai_agent.check_tools import check_twilio

        class Listing:
            def __init__(self, items):
                self.items = items

            def list(self, limit=100):
                return self.items

        class Forbidden:
            def create(self, **_kwargs):
                raise AssertionError("the check must not send or call")

        owned = SimpleNamespace(phone_number="+15550000000", capabilities={"sms": True, "voice": True})
        permission = SimpleNamespace(fetch=lambda: SimpleNamespace(low_risk_numbers_enabled=True))
        client = SimpleNamespace(
            api=SimpleNamespace(v2010=SimpleNamespace(
                accounts=lambda _sid: SimpleNamespace(
                    fetch=lambda: SimpleNamespace(status="active", type="Full")
                )
            )),
            incoming_phone_numbers=Listing([owned]),
            voice=SimpleNamespace(v1=SimpleNamespace(dialing_permissions=SimpleNamespace(
                countries=lambda _iso: permission
            ))),
            messages=Forbidden(),
            calls=Forbidden(),
        )
        env = {**TWILIO, "TEST_PHONE_NUMBER": "+962790000123", "HOSPITAL_TEST_NUMBER": "+962790000999"}
        import io
        from contextlib import redirect_stdout

        from unittest import mock

        # check_twilio loads the real .env; keep it out of os.environ for the other tests
        loader = mock.patch("ai_agent.check_tools.load_settings")
        loader.start()
        self.addCleanup(loader.stop)
        with redirect_stdout(io.StringIO()) as out:
            self.assertTrue(check_twilio(client=client, env=env))
        self.assertIn("All checks passed", out.getvalue())
        self.assertNotIn("790000123", out.getvalue())  # numbers are masked

        owned.phone_number = "+15559999999"  # FROM number not in the account
        with redirect_stdout(io.StringIO()):
            self.assertFalse(check_twilio(client=client, env=env))


if __name__ == "__main__":
    unittest.main()
