"""The agent's planner: which action comes next.

The local LLM (when configured) reads the goal and the facts of the case, proposes a plan, and
picks the next action. It can only pick from the actions that CODE allows at that moment
(allowed_now), and anything else falls back to the fixed plan (fixed_next). So:

- The detector's thresholds are never seen or changed here: the agent only runs after an alert.
- No call without a person's approval: call_hospital is allowed only after an approval, and the
  caller still refuses any call without the approval token (approval.py).
- The case cannot be ended early: "stop" is allowed only when no required step is left.
- If the LLM is off, slow, wrong or broken, the fixed plan runs exactly as before.

The planner never sees names, phone numbers, the location or the wearer's own words: only the
case facts below. Text in a wearer's reply therefore cannot steer the plan.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

GOAL = (
    "Get help for a smartwatch wearer whose heart rate stayed outside the safe range: check "
    "with the wearer, tell their emergency contacts, find nearby hospitals, and call one only "
    "after a person approves."
)

# Every action the agent can take. The planner may only ever choose one of these.
ACTIONS = {
    "ask_wearer": "countdown on the watch; the wearer may cancel or ask for help",
    "find_hospitals": "search the map for nearby hospitals",
    "retry_find_hospitals": "search once more if the first search found nothing",
    "notify_contacts": "send the alert to the emergency contacts",
    "request_approval": "ask a person to approve (or refuse) a hospital call",
    "call_hospital": "call the approved hospital",
    "stop": "end the case (code decides the outcome)",
}
FIXED_ORDER = ("ask_wearer", "find_hospitals", "notify_contacts", "request_approval", "call_hospital")
MAX_DECISIONS = 10  # far more than a case needs; afterwards only the fixed plan decides
MAX_REASON = 160


@dataclass
class CaseState:
    """The facts the planner may see. No personal data."""

    contacts_configured: bool
    wearer: str | None = None  # None (not asked), "dismissed", "no_answer", "help", "unavailable"
    searches: int = 0
    hospitals_found: int = 0
    contacts_notified: bool = False
    approval: str | None = None  # None, "approved", "refused", "timeout", "failed", "invalid"
    call: str | None = None  # None, "placed", "failed"

    def facts(self) -> dict:
        return {
            "wearer_check": self.wearer or "not asked yet",
            "contacts_configured": self.contacts_configured,
            "contacts_notified": self.contacts_notified,
            "hospital_searches": self.searches,
            "hospitals_found": self.hospitals_found,
            "approval": self.approval or "not asked yet",
            "call": self.call or "not made",
        }


def required_left(state: CaseState) -> list[str]:
    """Steps that must still happen before the case may end."""
    if state.wearer is None:
        return ["ask_wearer"]
    if state.wearer == "dismissed":
        return []
    left = []
    if state.contacts_configured and not state.contacts_notified:
        left.append("notify_contacts")
    if state.searches == 0:
        left.append("find_hospitals")
    if state.hospitals_found > 0 and state.approval is None:
        left.append("request_approval")
    if state.approval == "approved" and state.call is None:
        left.append("call_hospital")
    return left


def allowed_now(state: CaseState) -> list[str]:
    """The only actions that may run next. This is where the rules live, not in the LLM."""
    if state.wearer is None:
        return ["ask_wearer"]  # the wearer is always asked first
    if state.wearer == "dismissed" or state.call is not None:
        return ["stop"]
    if state.approval is not None and state.approval != "approved":
        return ["stop"]  # refused, no answer, invalid: no call, ever
    allowed = []
    if state.searches == 0:
        allowed.append("find_hospitals")
    elif state.hospitals_found == 0 and state.searches == 1 and state.approval is None:
        allowed.append("retry_find_hospitals")
    if state.contacts_configured and not state.contacts_notified:
        allowed.append("notify_contacts")
    contacts_done = state.contacts_notified or not state.contacts_configured
    if state.hospitals_found > 0 and state.approval is None and contacts_done:
        allowed.append("request_approval")  # contacts are told before anyone is asked to approve
    if state.approval == "approved" and state.call is None:
        allowed.append("call_hospital")
    if not required_left(state):
        allowed.append("stop")
    return allowed


def fixed_next(state: CaseState) -> str:
    """The fixed plan: the same order the agent always used."""
    allowed = allowed_now(state)
    for action in FIXED_ORDER:
        if action in allowed:
            return action
    return "stop"


@dataclass(frozen=True)
class Choice:
    action: str
    source: str  # "llm", "fixed" (fixed plan) or "rules" (only one action was allowed)
    reason: str


@dataclass
class FixedPlanner:
    """No LLM: always the fixed plan."""

    name: str = "fixed"

    def propose(self, state: CaseState) -> list[str] | None:
        return None

    def choose(self, state: CaseState, decisions_so_far: int) -> Choice:
        return Choice(fixed_next(state), "fixed", "fixed plan")


@dataclass
class LLMPlanner:
    """Asks the local LLM for the plan and each next action; falls back to the fixed plan."""

    assistant: object  # TriageAssistant (anything with ask_json)
    name: str = "llm"
    problems: list[str] = field(default_factory=list)

    def propose(self, state: CaseState) -> list[str] | None:
        answer = self._ask(
            "You plan the steps of a wearable emergency agent. Break the goal into an ordered "
            'list of actions. Return JSON {"plan": [action, ...]} using only these action names: '
            + ", ".join(a for a in ACTIONS if a != "stop")
            + ". Code enforces the safety rules; do not invent actions.",
            {"goal": GOAL, "actions": {k: v for k, v in ACTIONS.items() if k != "stop"},
             "case": state.facts()},
        )
        plan = answer.get("plan") if answer else None
        if (
            not isinstance(plan, list)
            or not 1 <= len(plan) <= 8
            or not all(isinstance(step, str) and step in ACTIONS and step != "stop" for step in plan)
        ):
            self.problems.append("proposed plan was missing or invalid; fixed plan shown")
            self._report(False, "proposed plan was missing or invalid")
            return None
        self._report(True)
        return list(dict.fromkeys(plan))  # each step once, in the model's order

    def choose(self, state: CaseState, decisions_so_far: int) -> Choice:
        allowed = allowed_now(state)
        if len(allowed) == 1:
            return Choice(allowed[0], "rules", "only allowed action")
        if decisions_so_far >= MAX_DECISIONS:
            return Choice(fixed_next(state), "fixed", "decision limit reached")
        answer = self._ask(
            "You pick the next action of a wearable emergency agent. Choose exactly one action "
            'from "allowed_now". Return JSON {"action": "<name>", "reason": "<short reason>"}. '
            "Code enforces the safety rules and decides the outcome.",
            {"goal": GOAL, "case": state.facts(),
             "allowed_now": {name: ACTIONS[name] for name in allowed}},
        )
        action = answer.get("action") if answer else None
        reason = answer.get("reason") if answer else None
        if not isinstance(action, str) or action not in allowed:
            problem = "no answer" if answer is None else f"action {str(action)[:30]!r} not allowed now"
            self.problems.append(problem)
            self._report(False, problem)
            return Choice(fixed_next(state), "fixed", f"LLM fallback: {problem}")
        self._report(True)
        text = " ".join(reason.split())[:MAX_REASON] if isinstance(reason, str) else ""
        return Choice(action, "llm", text or "no reason given")

    def _ask(self, system: str, facts: dict) -> dict | None:
        try:
            return self.assistant.ask_json(system, json.dumps(facts))
        except Exception:  # a broken planner must never stop the emergency plan
            return None

    def _report(self, used_model: bool, problem: str | None = None) -> None:
        """Tell the assistant how the planner job went, for the per-job status."""
        report = getattr(self.assistant, "report_job", None)
        if callable(report):
            warning = None if used_model else f"local LLM planner answer rejected ({problem}); fixed plan used"
            report("planner", used_model, warning)


def make_planner(assistant, mode: str = "") -> FixedPlanner | LLMPlanner:
    """AGENT_PLANNER=fixed turns the LLM planner off; otherwise it is used when the LLM is on."""
    if (mode or "").strip().lower() == "fixed" or assistant is None:
        return FixedPlanner()
    if not getattr(assistant, "enabled", False):
        return FixedPlanner()
    return LLMPlanner(assistant)
