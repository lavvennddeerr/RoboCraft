import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from ai_agent.agent import CHECK_IN_TEXT, EmergencyAgent, Outcome, format_plan, make_plan, write_case
from ai_agent.interaction import ApprovalResult, ScriptedInteraction, UserResponse
from ai_agent.models import AlertInfo, Contact, Hospital, Location, ToolError
from ai_agent.settings import Settings
from ai_agent.tools import DryRunCaller, DryRunSmsSender

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)
ALERT = AlertInfo(NOW, 150.0, 30.0)
CONTACTS = (Contact("Mother", "+962790000001"), Contact("Friend", "+962790000002"))
H1 = Hospital("Hospital One", 32.56, 35.85, 1.0, emergency=True)
H2 = Hospital("Hospital Two", 32.58, 35.86, 3.0)


class FakeFinder:
    def __init__(self, hospitals=(H1, H2)):
        self.hospitals, self.calls = list(hospitals), 0

    def find(self, location, limit=5):
        self.calls += 1
        return self.hospitals


class FailingFinder:
    def find(self, location, limit=5):
        raise ToolError("map service unreachable")


class BuggyFinder:
    def find(self, location, limit=5):
        raise RuntimeError("secret details 0790000001")


class SmsFailingFor(DryRunSmsSender):
    def __init__(self, bad_name):
        super().__init__()
        self.bad_name = bad_name

    def send(self, contact, text):
        if contact.name == self.bad_name:
            raise ToolError(f"SMS to {contact.phone[-3:]} failed")
        return super().send(contact, text)


class BrokenInteraction:
    def ask_wearer(self, text, seconds):
        raise RuntimeError("screen crashed")

    def ask_approval(self, text, hospitals, seconds):
        return None


def build(interaction, finder=None, sms=None, caller=None, contacts=CONTACTS):
    sms = sms if sms is not None else DryRunSmsSender()
    caller = caller if caller is not None else DryRunCaller()
    agent = EmergencyAgent(
        finder or FakeFinder(), sms, caller, interaction,
        Settings(wearer_name="Huda", contacts=contacts), clock=lambda: NOW,
    )
    return agent, sms, caller


def statuses(result):
    return {step.name: step.status for step in result.plan}


class WearerCancelsTests(unittest.TestCase):
    def test_cancel_with_reason_stops_everything(self):
        interaction = ScriptedInteraction(wearer=UserResponse("dismiss", "I was exercising"))
        agent, sms, caller = build(interaction)
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.DISMISSED)
        self.assertEqual(sms.sent, [])
        self.assertEqual(caller.calls, [])
        self.assertEqual(interaction.asked, ["wearer"])  # no approval was even asked for
        self.assertEqual(
            statuses(result),
            {"warn_wearer": "done", "text_contacts": "skipped", "find_hospitals": "skipped",
             "get_approval": "skipped", "call_hospital": "skipped"},
        )
        self.assertIn("I was exercising", result.plan[0].detail)

    def test_cancel_needs_a_reason(self):
        with self.assertRaises(ValueError):
            UserResponse("dismiss", "  ")
        with self.assertRaises(ValueError):
            UserResponse("maybe", "x")

    def test_cancel_does_not_even_search_for_hospitals(self):
        finder = FakeFinder()
        agent, _, _ = build(ScriptedInteraction(wearer=UserResponse("dismiss", "I am fine")), finder=finder)
        agent.handle(ALERT)
        self.assertEqual(finder.calls, 0)


class NoAnswerTests(unittest.TestCase):
    def test_no_answer_texts_everyone_then_calls_after_approval(self):
        agent, sms, caller = build(ScriptedInteraction(approve_number=1))
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)
        self.assertEqual([c.name for c, _ in sms.sent], ["Mother", "Friend"])
        self.assertEqual(result.sms_sent, 2)
        self.assertEqual([h.name for h, _ in caller.calls], ["Hospital One"])
        self.assertEqual(set(statuses(result).values()), {"done"})
        self.assertIn("TEST", sms.sent[0][1])  # prototype messages say they are tests
        self.assertIn("Hospital One", caller.calls[0][1])

    def test_wearer_asking_for_help_does_not_wait(self):
        agent, sms, caller = build(ScriptedInteraction(wearer=UserResponse("need_help"), approve_number=1))
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)
        self.assertIn("asked for help", result.plan[0].detail)

    def test_person_can_change_the_hospital(self):
        agent, _, caller = build(ScriptedInteraction(approve_number=2))
        result = agent.handle(ALERT)
        self.assertEqual(result.hospital, H2)
        self.assertEqual([h.name for h, _ in caller.calls], ["Hospital Two"])
        self.assertIn("changed by the person", result.plan[3].detail)


class NoCallWithoutApprovalTests(unittest.TestCase):
    def test_refused_approval_means_no_call(self):
        agent, sms, caller = build(ScriptedInteraction(approval=ApprovalResult(False, note="not needed")))
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.NOT_APPROVED)
        self.assertEqual(caller.calls, [])
        self.assertEqual(len(sms.sent), 2)  # contacts were already told; that does not need approval
        self.assertEqual(statuses(result)["call_hospital"], "skipped")

    def test_refusal_that_still_names_a_hospital_means_no_call(self):
        agent, _, caller = build(ScriptedInteraction(approval=ApprovalResult(False, H1, "no")))
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.NOT_APPROVED)
        self.assertEqual(caller.calls, [])

    def test_no_answer_to_the_approval_question_means_no_call(self):
        agent, _, caller = build(ScriptedInteraction())  # nobody answers anything
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.APPROVAL_TIMEOUT)
        self.assertEqual(caller.calls, [])
        self.assertEqual(statuses(result)["get_approval"], "failed")
        self.assertIn("no call will be made", result.plan[3].detail)

    def test_approving_a_hospital_that_was_not_offered_means_no_call(self):
        stranger = Hospital("Stranger", 0.0, 0.0, 99.0)
        agent, _, caller = build(ScriptedInteraction(approval=ApprovalResult(True, stranger)))
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.NOT_APPROVED)
        self.assertEqual(caller.calls, [])

    def test_approval_must_name_a_hospital(self):
        with self.assertRaises(ValueError):
            ApprovalResult(True)

    def test_the_call_tool_itself_refuses_without_a_token(self):
        with self.assertRaises(ToolError):
            DryRunCaller().call(H1, "script", None)

    def test_approval_question_that_crashes_means_no_call(self):
        agent, _, caller = build(BrokenInteraction())
        result = agent.handle(ALERT)
        self.assertEqual(caller.calls, [])
        self.assertNotEqual(result.outcome, Outcome.HOSPITAL_CALLED)


class ToolFailureTests(unittest.TestCase):
    def test_no_hospital_found_stops_before_approval_and_call(self):
        interaction = ScriptedInteraction(approve_number=1)
        agent, sms, caller = build(interaction, finder=FailingFinder())
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.NO_HOSPITAL)
        self.assertEqual(len(sms.sent), 2)  # the contacts were still told
        self.assertEqual(caller.calls, [])
        self.assertEqual(interaction.asked, ["wearer"])
        self.assertIn("emergency number", result.plan[4].detail)

    def test_empty_hospital_list_is_a_failure_too(self):
        agent, _, caller = build(ScriptedInteraction(approve_number=1), finder=FakeFinder(hospitals=[]))
        self.assertEqual(agent.handle(ALERT).outcome, Outcome.NO_HOSPITAL)
        self.assertEqual(caller.calls, [])

    def test_one_failed_sms_does_not_stop_the_others_or_the_plan(self):
        agent, sms, caller = build(ScriptedInteraction(approve_number=1), sms=SmsFailingFor("Mother"))
        result = agent.handle(ALERT)
        self.assertEqual([c.name for c, _ in sms.sent], ["Friend"])
        self.assertEqual(result.sms_sent, 1)
        self.assertEqual(statuses(result)["text_contacts"], "done")
        self.assertIn("1 of 2 sent", result.plan[1].detail)
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)

    def test_all_sms_failing_is_recorded_and_the_plan_continues(self):
        agent, _, _ = build(ScriptedInteraction(approve_number=1), sms=SmsFailingFor("Mother"),
                            contacts=(CONTACTS[0],))
        result = agent.handle(ALERT)
        self.assertEqual(statuses(result)["text_contacts"], "failed")
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)

    def test_failed_call_is_recorded(self):
        class RefusingCaller:
            def call(self, hospital, script, token):
                raise ToolError("line busy")

        agent, _, _ = build(ScriptedInteraction(approve_number=1), caller=RefusingCaller())
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.CALL_FAILED)
        self.assertEqual(statuses(result)["call_hospital"], "failed")

    def test_a_bug_in_a_tool_is_recorded_without_its_message_and_does_not_crash(self):
        agent, _, caller = build(ScriptedInteraction(approve_number=1), finder=BuggyFinder())
        result = agent.handle(ALERT)
        self.assertEqual(result.outcome, Outcome.NO_HOSPITAL)
        self.assertIn("RuntimeError", result.plan[2].detail)
        self.assertNotIn("0790000001", result.plan[2].detail)  # the bug's message is not copied

    def test_a_broken_countdown_is_not_treated_as_the_wearer_being_fine(self):
        agent, sms, _ = build(BrokenInteraction())
        result = agent.handle(ALERT)
        self.assertEqual(statuses(result)["warn_wearer"], "failed")
        self.assertEqual(len(sms.sent), 2)  # the plan carried on

    def test_no_contacts_skips_the_text_step(self):
        agent, sms, _ = build(ScriptedInteraction(approve_number=1), contacts=())
        result = agent.handle(ALERT)
        self.assertEqual(statuses(result)["text_contacts"], "skipped")
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)


class PlanAndLogTests(unittest.TestCase):
    def test_plan_has_five_steps_in_order(self):
        self.assertEqual(
            [s.name for s in make_plan(True)],
            ["warn_wearer", "text_contacts", "find_hospitals", "get_approval", "call_hospital"],
        )
        self.assertEqual(make_plan(False)[1].status, "skipped")

    def test_every_step_is_decided_at_the_end(self):
        for interaction in (
            ScriptedInteraction(wearer=UserResponse("dismiss", "x")),
            ScriptedInteraction(approve_number=1),
            ScriptedInteraction(),
            ScriptedInteraction(approval=ApprovalResult(False)),
        ):
            result = build(interaction)[0].handle(ALERT)
            self.assertNotIn("pending", statuses(result).values())

    def test_format_plan_shows_every_step(self):
        text = format_plan(build(ScriptedInteraction(approve_number=1))[0].handle(ALERT).plan)
        for name in ("warn_wearer", "text_contacts", "find_hospitals", "get_approval", "call_hospital"):
            self.assertIn(name, text)

    def test_audit_log_is_valid_json_per_line_and_holds_no_phone_numbers(self):
        agent, _, _ = build(ScriptedInteraction(approve_number=1), sms=SmsFailingFor("Mother"))
        result = agent.handle(ALERT)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "logs" / "cases.jsonl"
            write_case(result, ALERT, path)
            write_case(result, ALERT, path)
            lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        record = json.loads(lines[0])
        self.assertEqual(record["outcome"], "hospital_called")
        self.assertEqual(record["hospital"], "Hospital One")
        self.assertEqual(len(record["plan"]), 5)
        for number in ("962790000001", "962790000002", "Mother", "Friend"):
            self.assertNotIn(number, lines[0])


if __name__ == "__main__":
    unittest.main()


class CheckInQuestionTests(unittest.TestCase):
    """The wearer is asked one fixed, plain question; the answers and the paths after it are unchanged."""

    class Recording(ScriptedInteraction):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.texts = []

        def ask_wearer(self, text, seconds):
            self.texts.append(text)
            return super().ask_wearer(text, seconds)

    class Assistant:
        """An assistant whose own check-in wording must not be used."""

        def contextualize_alert(self, _alert):
            raise AssertionError("the check-in question is fixed")

        def briefing(self, *_args, **_kwargs):
            raise RuntimeError("use the template")

    def test_the_question_says_what_happens_next(self):
        self.assertEqual(CHECK_IN_TEXT, "Abnormal heart rate. Alerting your contact unless you tap I'm OK.")
        for assistant in (None, self.Assistant()):
            with self.subTest(assistant=assistant):
                interaction = self.Recording(approve_number=1)
                EmergencyAgent(FakeFinder(), DryRunSmsSender(), DryRunCaller(), interaction,
                               Settings(contacts=CONTACTS), clock=lambda: NOW, assistant=assistant).handle(ALERT)
                self.assertEqual(interaction.texts, [CHECK_IN_TEXT])

    def test_im_ok_help_and_no_answer_keep_their_paths(self):
        cases = {
            "fine": (UserResponse("dismiss", "I am fine"), Outcome.DISMISSED, 0),
            "help": (UserResponse("need_help"), Outcome.HOSPITAL_CALLED, 2),
            "no answer": (None, Outcome.HOSPITAL_CALLED, 2),
        }
        for name, (response, outcome, told) in cases.items():
            with self.subTest(name=name):
                sms, caller = DryRunSmsSender(), DryRunCaller()
                interaction = self.Recording(wearer=response, approve_number=1)
                result = EmergencyAgent(FakeFinder(), sms, caller, interaction, Settings(contacts=CONTACTS),
                                        clock=lambda: NOW).handle(ALERT)
                self.assertEqual(result.outcome, outcome)
                self.assertEqual(len(sms.sent), told)
                self.assertEqual(interaction.asked.count("approval"), 0 if outcome == Outcome.DISMISSED else 1)
