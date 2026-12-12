"""The LLM planner may choose the next action, but code decides what is allowed."""
import json
import tempfile
import unittest
from pathlib import Path

from ai_agent.agent import EmergencyAgent, Outcome, write_case
from ai_agent.interaction import ApprovalResult, ScriptedInteraction, UserResponse
from ai_agent.models import ToolError
from ai_agent.planner import (
    FIXED_ORDER,
    MAX_DECISIONS,
    CaseState,
    FixedPlanner,
    LLMPlanner,
    allowed_now,
    fixed_next,
    make_planner,
    required_left,
)
from ai_agent.settings import Settings
from ai_agent.tools import DryRunCaller, DryRunSmsSender
from tests.test_agent import ALERT, CONTACTS, H1, NOW, FailingFinder, FakeFinder


class FakeAssistant:
    """Stands in for the local LLM: answers from a script and records every prompt."""

    enabled = True

    def __init__(self, answers=None, actions=None, plan=None, broken=False):
        self.actions = list(actions or [])  # next-action answers, in order
        self.plan = plan
        self.broken = broken
        self.prompts: list[str] = []

    def ask_json(self, system, prompt):
        self.prompts.append(system + "\n" + prompt)
        if self.broken:
            raise RuntimeError("model crashed")
        if '"plan"' in system:
            return {"plan": self.plan} if self.plan is not None else None
        if not self.actions:
            return None
        answer = self.actions.pop(0)
        return answer if isinstance(answer, dict) or answer is None else {"action": answer, "reason": "test"}


class FailsOnceFinder(FakeFinder):
    def find(self, location, limit=5):
        self.calls += 1
        if self.calls == 1:
            raise ToolError("map service busy")
        return self.hospitals


def run(planner, interaction=None, finder=None, contacts=CONTACTS):
    sms, caller = DryRunSmsSender(), DryRunCaller()
    agent = EmergencyAgent(
        finder or FakeFinder(), sms, caller,
        interaction or ScriptedInteraction(approve_number=1),
        Settings(wearer_name="Huda", contacts=contacts), clock=lambda: NOW, planner=planner,
    )
    return agent.handle(ALERT), sms, caller


def summary(result):
    return (result.outcome, [(s.name, s.status) for s in result.plan], result.sms_sent)


class AllowedActionTests(unittest.TestCase):
    def test_the_wearer_is_always_asked_first(self):
        self.assertEqual(allowed_now(CaseState(contacts_configured=True)), ["ask_wearer"])

    def test_after_a_dismissal_only_stop(self):
        state = CaseState(contacts_configured=True, wearer="dismissed")
        self.assertEqual(allowed_now(state), ["stop"])
        self.assertEqual(required_left(state), [])

    def test_stop_is_refused_while_required_steps_are_left(self):
        state = CaseState(contacts_configured=True, wearer="no_answer")
        self.assertNotIn("stop", allowed_now(state))
        self.assertEqual(set(required_left(state)), {"notify_contacts", "find_hospitals"})
        state.contacts_notified, state.searches, state.hospitals_found = True, 1, 2
        self.assertNotIn("stop", allowed_now(state))  # approval still needed
        self.assertEqual(required_left(state), ["request_approval"])

    def test_contacts_are_told_before_approval_is_asked(self):
        state = CaseState(contacts_configured=True, wearer="help", searches=1, hospitals_found=2)
        self.assertNotIn("request_approval", allowed_now(state))
        state.contacts_notified = True
        self.assertIn("request_approval", allowed_now(state))

    def test_no_contacts_means_approval_can_follow_the_search(self):
        state = CaseState(contacts_configured=False, wearer="help", searches=1, hospitals_found=2)
        self.assertIn("request_approval", allowed_now(state))

    def test_a_call_is_only_allowed_after_approval(self):
        state = CaseState(True, "help", 1, 2, True)
        self.assertNotIn("call_hospital", allowed_now(state))
        state.approval = "approved"
        self.assertEqual(allowed_now(state), ["call_hospital"])

    def test_without_approval_only_stop(self):
        for approval in ("refused", "timeout", "failed", "invalid"):
            with self.subTest(approval=approval):
                state = CaseState(True, "help", 1, 2, True, approval=approval)
                self.assertEqual(allowed_now(state), ["stop"])

    def test_one_retry_only_after_an_empty_search(self):
        state = CaseState(True, "help", searches=1, hospitals_found=0)
        self.assertIn("retry_find_hospitals", allowed_now(state))
        state.searches = 2
        self.assertNotIn("retry_find_hospitals", allowed_now(state))
        state.searches, state.hospitals_found = 1, 2
        self.assertNotIn("retry_find_hospitals", allowed_now(state))

    def test_fixed_plan_order(self):
        state, order = CaseState(contacts_configured=True), []
        effects = {
            "ask_wearer": lambda: setattr(state, "wearer", "no_answer"),
            "find_hospitals": lambda: (setattr(state, "searches", 1), setattr(state, "hospitals_found", 2)),
            "notify_contacts": lambda: setattr(state, "contacts_notified", True),
            "request_approval": lambda: setattr(state, "approval", "approved"),
            "call_hospital": lambda: setattr(state, "call", "placed"),
        }
        while (action := fixed_next(state)) != "stop":
            order.append(action)
            effects[action]()
        self.assertEqual(tuple(order), FIXED_ORDER)


class LLMChoosesTests(unittest.TestCase):
    def test_llm_may_tell_contacts_before_searching(self):
        planner = LLMPlanner(FakeAssistant(actions=["notify_contacts", "find_hospitals", "request_approval", "stop"]))
        result, sms, caller = run(planner)
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)
        self.assertEqual(
            [d.action for d in result.decisions],
            ["ask_wearer", "notify_contacts", "find_hospitals", "request_approval", "call_hospital", "stop"],
        )
        self.assertEqual(result.decisions[1].source, "llm")
        self.assertNotIn("Hospital One", sms.sent[0][1])  # no hospital known yet when told
        self.assertEqual(len(caller.calls), 1)

    def test_llm_retry_finds_hospitals_after_a_failed_search(self):
        planner = LLMPlanner(FakeAssistant(actions=["find_hospitals", "retry_find_hospitals", "notify_contacts"]))
        result, _, caller = run(planner, finder=FailsOnceFinder())
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)
        self.assertIn("second search", result.plan[2].detail)
        # the fixed plan does not retry
        fixed, _, _ = run(FixedPlanner(), finder=FailsOnceFinder())
        self.assertEqual(fixed.outcome, Outcome.NO_HOSPITAL)

    def test_the_llm_plan_is_shown_when_valid(self):
        plan = ["ask_wearer", "find_hospitals", "notify_contacts", "request_approval", "call_hospital"]
        result, _, _ = run(LLMPlanner(FakeAssistant(plan=plan)))
        self.assertEqual(result.proposed_plan, plan)
        self.assertEqual(result.planner, "llm")

    def test_an_invalid_llm_plan_shows_the_fixed_plan(self):
        for plan in (["ask_wearer", "send_ambulance"], [], "call everyone", ["stop"]):
            with self.subTest(plan=plan):
                result, _, _ = run(LLMPlanner(FakeAssistant(plan=plan)))
                self.assertEqual(result.proposed_plan, list(FIXED_ORDER))


class CodeHasTheLastWordTests(unittest.TestCase):
    def test_llm_cannot_call_before_a_person_approves(self):
        planner = LLMPlanner(FakeAssistant(actions=["call_hospital"] * 10))
        result, _, caller = run(planner, ScriptedInteraction(approval=ApprovalResult(False)))
        self.assertEqual(result.outcome, Outcome.NOT_APPROVED)
        self.assertEqual(caller.calls, [])
        self.assertTrue(all(d.action != "call_hospital" for d in result.decisions))

    def test_llm_cannot_end_the_case_early(self):
        planner = LLMPlanner(FakeAssistant(actions=["stop"] * 10))
        result, sms, caller = run(planner)
        self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)
        self.assertEqual(len(sms.sent), 2)
        self.assertEqual(len(caller.calls), 1)

    def test_invented_or_malformed_actions_fall_back_to_the_fixed_plan(self):
        # In a normal case the LLM has one real choice (search first or tell contacts first);
        # every other step has a single allowed action and needs no LLM.
        for answer in ("send_ambulance", "call_hospital", {"action": 7}, {"reason": "none"},
                       {"action": "find_hospitals "}, None):
            with self.subTest(answer=answer):
                result, _, _ = run(LLMPlanner(FakeAssistant(actions=[answer])))
                self.assertEqual(result.outcome, Outcome.HOSPITAL_CALLED)
                fallbacks = [d for d in result.decisions if d.reason.startswith("LLM fallback")]
                self.assertEqual(len(fallbacks), 1)
                self.assertEqual((fallbacks[0].source, fallbacks[0].action), ("fixed", "find_hospitals"))

    def test_the_llm_is_only_asked_when_there_is_a_real_choice(self):
        assistant = FakeAssistant(actions=["find_hospitals"])
        result, _, _ = run(LLMPlanner(assistant))
        choices = [p for p in assistant.prompts if "allowed_now" in p]
        self.assertEqual(len(choices), 1)
        self.assertEqual(
            [d.reason for d in result.decisions].count("only allowed action"), len(result.decisions) - 1
        )

    def test_a_dismissal_stops_whatever_the_llm_wants(self):
        planner = LLMPlanner(FakeAssistant(actions=["notify_contacts"] * 5))
        interaction = ScriptedInteraction(wearer=UserResponse("dismiss", "I am fine"))
        result, sms, caller = run(planner, interaction)
        self.assertEqual(result.outcome, Outcome.DISMISSED)
        self.assertEqual((sms.sent, caller.calls), ([], []))
        self.assertEqual([d.action for d in result.decisions], ["ask_wearer", "stop"])

    def test_decision_limit_hands_over_to_the_fixed_plan(self):
        planner = LLMPlanner(FakeAssistant(actions=["find_hospitals"] * 20))
        choice = planner.choose(CaseState(True, "help"), MAX_DECISIONS)
        self.assertEqual((choice.source, choice.reason), ("fixed", "decision limit reached"))

    def test_the_planner_never_sees_names_numbers_location_or_wearer_words(self):
        assistant = FakeAssistant(actions=["find_hospitals", "notify_contacts"])
        interaction = ScriptedInteraction(wearer=UserResponse("need_help"), approve_number=1)
        run(LLMPlanner(assistant), interaction)
        prompts = "\n".join(assistant.prompts)
        for private in ("Huda", "Mother", "+9627", "0790", "32.5", "35.8", "Hospital One"):
            self.assertNotIn(private, prompts)


class FallbackIsTheOldAgentTests(unittest.TestCase):
    SCENARIOS = {
        "approved": dict(interaction=ScriptedInteraction(approve_number=1)),
        "changed hospital": dict(interaction=ScriptedInteraction(approve_number=2)),
        "refused": dict(interaction=ScriptedInteraction(approval=ApprovalResult(False))),
        "no approval answer": dict(interaction=ScriptedInteraction()),
        "dismissed": dict(interaction=ScriptedInteraction(wearer=UserResponse("dismiss", "x"))),
        "no hospital": dict(finder=FailingFinder()),
        "no contacts": dict(contacts=()),
    }

    def same_as_fixed(self, planner_factory):
        for name, options in self.SCENARIOS.items():
            with self.subTest(scenario=name):
                fixed, _, fixed_calls = run(FixedPlanner(), **_fresh(options))
                other, _, other_calls = run(planner_factory(), **_fresh(options))
                self.assertEqual(summary(other), summary(fixed))
                self.assertEqual(len(other_calls.calls), len(fixed_calls.calls))

    def test_llm_down_gives_exactly_the_fixed_plan(self):
        self.same_as_fixed(lambda: LLMPlanner(FakeAssistant(actions=[])))

    def test_llm_crashing_gives_exactly_the_fixed_plan(self):
        self.same_as_fixed(lambda: LLMPlanner(FakeAssistant(broken=True)))

    def test_llm_choosing_the_fixed_order_gives_the_same_result(self):
        self.same_as_fixed(lambda: LLMPlanner(FakeAssistant(actions=list(FIXED_ORDER[1:]) + ["stop"])))


class WiringTests(unittest.TestCase):
    def test_make_planner(self):
        class Off:
            enabled = False

        self.assertEqual(make_planner(None).name, "fixed")
        self.assertEqual(make_planner(Off()).name, "fixed")
        self.assertEqual(make_planner(FakeAssistant()).name, "llm")
        self.assertEqual(make_planner(FakeAssistant(), "fixed").name, "fixed")
        self.assertEqual(make_planner(FakeAssistant(), " FIXED ").name, "fixed")

    def test_default_agent_uses_the_fixed_plan(self):
        result, _, _ = run(None)
        self.assertEqual(result.planner, "fixed")
        self.assertTrue(all(d.source in ("fixed", "rules") for d in result.decisions))

    def test_steps_with_only_one_allowed_action_are_labelled_code_rules(self):
        for planner in (None, LLMPlanner(FakeAssistant(actions=["notify_contacts"]))):
            with self.subTest(planner=getattr(planner, "name", "fixed")):
                result, _, _ = run(planner)
                for decision in result.decisions:
                    only_one = decision.reason == "only allowed action"
                    self.assertEqual(decision.source == "rules", only_one, decision)
                # asking the wearer first and stopping at the end are never a choice
                self.assertEqual(result.decisions[0].source, "rules")
                self.assertEqual(result.decisions[-1].source, "rules")
                self.assertIn("llm" if planner else "fixed", {d.source for d in result.decisions})

    def test_audit_log_records_who_decided(self):
        result, _, _ = run(LLMPlanner(FakeAssistant(actions=["notify_contacts"])))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.jsonl"
            write_case(result, ALERT, path)
            record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(record["planner"], "llm")
        self.assertEqual(record["decisions"][1], {"action": "notify_contacts", "source": "llm", "reason": "test"})
        self.assertNotIn("+9627", path.name + json.dumps(record))


class WatchPageTests(unittest.TestCase):
    """What the watch page shows: the plan without repeats, and live progress."""

    def test_the_proposed_plan_has_no_repeated_steps(self):
        plan = ["ask_wearer", "find_hospitals", "find_hospitals", "notify_contacts",
                "find_hospitals", "request_approval", "call_hospital", "notify_contacts"]
        result, _, _ = run(LLMPlanner(FakeAssistant(plan=plan)))
        self.assertEqual(
            result.proposed_plan,
            ["ask_wearer", "find_hospitals", "notify_contacts", "request_approval", "call_hospital"],
        )

    def test_progress_is_reported_after_the_plan_and_after_every_decision(self):
        seen = []
        agent = EmergencyAgent(
            FakeFinder(), DryRunSmsSender(), DryRunCaller(), ScriptedInteraction(approve_number=1),
            Settings(wearer_name="Huda", contacts=CONTACTS), clock=lambda: NOW,
            planner=LLMPlanner(FakeAssistant(actions=["notify_contacts"])),
            on_progress=lambda r: seen.append((list(r.proposed_plan), [d.action for d in r.decisions])),
        )
        result = agent.handle(ALERT)
        self.assertEqual(len(seen), 1 + len(result.decisions))
        self.assertEqual(seen[0][1], [])  # the plan is shown before the first decision
        self.assertEqual([len(actions) for _, actions in seen], list(range(len(result.decisions) + 1)))
        self.assertEqual(seen[-1][1][-1], "stop")

    def test_a_broken_observer_never_stops_the_case(self):
        def broken(_result):
            raise RuntimeError("screen went away")

        agent = EmergencyAgent(
            FakeFinder(), DryRunSmsSender(), DryRunCaller(), ScriptedInteraction(approve_number=1),
            Settings(wearer_name="Huda", contacts=CONTACTS), clock=lambda: NOW, on_progress=broken,
        )
        expected, _, _ = run(None)
        self.assertEqual(summary(agent.handle(ALERT)), summary(expected))


def _fresh(options):
    """Scenario options with a new interaction/finder each run (they record what happened)."""
    fresh = dict(options)
    if "interaction" in fresh:
        old = fresh["interaction"]
        fresh["interaction"] = ScriptedInteraction(old.wearer, old.approval, old.approve_number)
    if "finder" in fresh:
        fresh["finder"] = type(fresh["finder"])()
    return fresh


if __name__ == "__main__":
    unittest.main()
