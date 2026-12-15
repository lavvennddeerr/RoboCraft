"""The emergency agent: it takes a goal, breaks it into steps, and uses tools to carry them out.

Goal: "get help for a wearer whose heart rate stayed outside the safe range while at rest".

The plan (visible, with a status for every step):
  1. warn_wearer     countdown; the wearer can cancel with a reason. Silence means they may be unable to answer.
  2. text_contacts   SMS to the saved contacts (sent even if no hospital was found).
  3. find_hospitals  nearest hospitals from a map service.
  Steps 2 and 3 are listed in this order, but the hospital search runs first so the contacts'
  message can name the nearest hospital.
  4. get_approval    a person approves (and may change) the hospital. No approval, no call.
  5. call_hospital   only with an approval token.

What happens when something goes wrong is decided here and covered by tests:
  wearer cancels -> stop, nothing is sent        no answer from the wearer -> continue
  SMS fails -> record it and continue             no hospital found -> stop, tell the person
  nobody approves in time -> stop, no call        approval refused -> stop, no call
  call fails -> record it

Who picks the next step (planner.py): with the local LLM on, the LLM proposes a plan for the goal
and picks each next action, but only from the actions code allows at that moment. Code still
enforces every rule above (wearer first, contacts before approval, no call without a person's
approval and its token, no early stop) and decides the outcome. With the LLM off, slow or wrong,
the fixed order above runs, exactly as before. Every decision is logged with who made it.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Callable

from ai_agent.approval import issue_token
from ai_agent.interaction import Interaction
from ai_agent.llm import TriageAssistant
from ai_agent.models import AlertInfo, Hospital, Location, ToolError
from ai_agent.planner import (
    ACTIONS,
    FIXED_ORDER,
    MAX_DECISIONS,
    CaseState,
    Choice,
    FixedPlanner,
    allowed_now,
    fixed_next,
)
from ai_agent.settings import Settings
from ai_agent.tools import (
    HospitalCaller,
    HospitalFinder,
    SmsSender,
    build_call_script,
    build_sms,
)

LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "cases.jsonl"


# The one question the wearer is asked (at most once per episode).
CHECK_IN_TEXT = "Abnormal heart rate. Alerting your contact unless you tap I'm OK."


class Outcome(str, Enum):
    DISMISSED = "dismissed"
    HOSPITAL_CALLED = "hospital_called"
    NOT_APPROVED = "not_approved"
    APPROVAL_TIMEOUT = "approval_timeout"
    NO_HOSPITAL = "no_hospital_found"
    CALL_FAILED = "call_failed"


@dataclass
class Step:
    name: str
    tool: str
    why: str
    status: str = "pending"  # pending, done, skipped or failed
    detail: str = ""


@dataclass(frozen=True)
class Event:
    time: datetime
    step: str
    status: str
    detail: str


@dataclass
class CaseResult:
    case_id: str
    outcome: Outcome
    plan: list[Step]
    events: list[Event]
    sms_sent: int = 0
    hospital: Hospital | None = None
    planner: str = "fixed"  # "llm" or "fixed"
    proposed_plan: list[str] = field(default_factory=list)  # the plan shown for the goal
    decisions: list[Choice] = field(default_factory=list)  # every action, who chose it and why


@dataclass
class _Case:
    """What the actions of one case share while it runs."""

    settings: Settings
    state: CaseState
    wearer_status: str = "no response during check-in"
    hospitals: list[Hospital] = field(default_factory=list)
    chosen: Hospital | None = None


def make_plan(has_contacts: bool) -> list[Step]:
    """Break the goal into steps. A step that cannot apply is marked skipped from the start."""
    plan = [
        Step("warn_wearer", "wearer", "A false alarm is cancelled by the wearer; silence may mean they cannot answer"),
        Step("text_contacts", "sms", "People who can reach the wearer should know"),
        Step("find_hospitals", "map", "Choose the nearest hospital"),
        Step("get_approval", "person", "A person must approve (or change) the hospital before any call"),
        Step("call_hospital", "phone", "Tell the hospital about the possible emergency"),
    ]
    if not has_contacts:
        plan[1].status, plan[1].detail = "skipped", "no saved contacts"
    return plan


def format_plan(plan: list[Step]) -> str:
    marks = {"pending": "[ ]", "done": "[x]", "skipped": "[-]", "failed": "[!]"}
    return "\n".join(
        f"  {marks[step.status]} {step.name:<15} ({step.tool})  {step.detail or step.why}" for step in plan
    )


class EmergencyAgent:
    def __init__(
        self,
        finder: HospitalFinder,
        sms: SmsSender,
        caller: HospitalCaller,
        interaction: Interaction,
        settings: Settings,
        test_mode: bool = True,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        assistant: TriageAssistant | None = None,
        location_provider: Callable[[], Location] | None = None,
        planner=None,
        on_progress: Callable[[CaseResult], None] | None = None,
    ) -> None:
        # Called after the plan is proposed and after every decision, so a screen can follow
        # the case while it runs. A broken observer never stops the case.
        self.on_progress = on_progress
        # Picks the next action (see planner.py). Default: the fixed plan, no LLM.
        self.planner = planner if planner is not None else FixedPlanner()
        self.finder, self.sms, self.caller = finder, sms, caller
        self.interaction, self.settings = interaction, settings
        self.test_mode = test_mode  # messages say they are tests. Keep True until a real deployment.
        self.clock = clock
        self.assistant = assistant
        self.location_provider = location_provider

    def handle(self, alert: AlertInfo) -> CaseResult:
        """Work towards the goal one action at a time. The planner picks each action, but only
        from what planner.allowed_now() permits; every action below is ordinary code."""
        plan = make_plan(bool(self.settings.contacts))
        steps = {step.name: step for step in plan}
        events: list[Event] = []
        result = CaseResult(uuid.uuid4().hex[:8], Outcome.NOT_APPROVED, plan, events)
        case = _Case(self.settings, CaseState(contacts_configured=bool(self.settings.contacts)))
        planner = self.planner
        result.planner = planner.name
        proposed = None
        try:
            proposed = planner.propose(case.state)
        except Exception:
            proposed = None
        result.proposed_plan = proposed or list(FIXED_ORDER)
        self._report(result)

        def note(step: Step, status: str, detail: str = "") -> None:
            step.status, step.detail = status, detail
            events.append(Event(self.clock(), step.name, status, detail))

        actions = {
            "ask_wearer": lambda: self._ask_wearer(alert, case, steps, note),
            "find_hospitals": lambda: self._find_hospitals(case, steps, note),
            "retry_find_hospitals": lambda: self._find_hospitals(case, steps, note, retry=True),
            "notify_contacts": lambda: self._notify_contacts(alert, case, steps, note, result),
            "request_approval": lambda: self._request_approval(alert, case, steps, note, result),
            "call_hospital": lambda: self._call_hospital(alert, case, steps, note),
        }
        # Every action can run at most once (retry once), so a case needs at most 7 decisions;
        # the loop limit is only a last guard.
        for _ in range(MAX_DECISIONS + len(ACTIONS)):
            allowed = allowed_now(case.state)
            if len(allowed) == 1:  # nothing to choose: the code's rules decide this step
                choice = Choice(allowed[0], "rules", "only allowed action")
            else:
                try:
                    choice = planner.choose(case.state, len(result.decisions))
                except Exception:
                    choice = Choice(fixed_next(case.state), "fixed", "planner failed")
            if choice.action not in allowed:  # never trust the planner: code has the last word
                choice = Choice(fixed_next(case.state), "fixed", f"{choice.action!r} not allowed now")
            result.decisions.append(choice)
            self._report(result)
            if choice.action == "stop":
                break
            actions[choice.action]()
        return self._finish(result, case, note)

    def _report(self, result: CaseResult) -> None:
        if self.on_progress is not None:
            try:
                self.on_progress(result)
            except Exception:
                pass

    def _ask_wearer(self, alert: AlertInfo, case: "_Case", steps, note) -> None:
        # One fixed, short question: the wearer is asked at most once per episode, so it says
        # plainly what happens next. The details (pulse, range) are on the watch screen.
        check_in = CHECK_IN_TEXT
        ok, response = self._safely(
            lambda: self.interaction.ask_wearer(
                check_in, case.settings.countdown_seconds
            )
        )
        if not ok:  # the countdown itself failed; that is NOT "the wearer is fine", so carry on
            note(steps["warn_wearer"], "failed", response)
            case.wearer_status, case.state.wearer = "wearer check-in unavailable", "unavailable"
        elif response is None:
            note(steps["warn_wearer"], "done", f"no answer in {case.settings.countdown_seconds:.0f} s")
            case.wearer_status, case.state.wearer = "no response during check-in", "no_answer"
        elif response.kind == "dismiss":
            note(steps["warn_wearer"], "done", f"wearer cancelled: {response.reason}")
            case.state.wearer = "dismissed"
            return
        else:
            note(steps["warn_wearer"], "done", "wearer asked for help")
            case.wearer_status, case.state.wearer = "wearer requested help", "help"

        # Refresh the location after the wearer check-in; browser GPS may have changed.
        if self.location_provider is not None:
            ok, fresh = self._safely(self.location_provider)
            if ok and (fresh is None or isinstance(fresh, Location)):
                case.settings = replace(case.settings, location=fresh)

    def _find_hospitals(self, case: "_Case", steps, note, retry: bool = False) -> None:
        case.state.searches += 1
        again = " (second search)" if retry else ""
        if case.settings.location is None:
            note(steps["find_hospitals"], "failed",
                 "the wearer's location is not available, so no hospital can be searched" + again)
            case.hospitals = []
            case.state.hospitals_found = 0
            return
        ok, found = self._safely(lambda: self.finder.find(case.settings.location, limit=5))
        if not ok or not found:
            note(steps["find_hospitals"], "failed",
                 (found if not ok else "the map service returned no hospital") + again)
            case.hospitals = []
        else:
            case.hospitals = found
            note(steps["find_hospitals"], "done",
                 f"{len(found)} found, nearest: {found[0].name} ({found[0].distance_km} km){again}")
        case.state.hospitals_found = len(case.hospitals)

    def _notify_contacts(self, alert: AlertInfo, case: "_Case", steps, note, result) -> None:
        # Notify contacts even if the map lookup failed.
        result.sms_sent = self._text_contacts(
            alert,
            steps["text_contacts"],
            note,
            case.settings,
            case.hospitals[0] if case.hospitals else None,
            case.wearer_status,
        )
        case.state.contacts_notified = True

    def _request_approval(self, alert: AlertInfo, case: "_Case", steps, note, result) -> None:
        settings, hospitals = case.settings, case.hospitals
        approval_prompt = self._compose(
            lambda: self.assistant.briefing(
                alert,
                settings.location,
                hospitals[0],
                audience="approval",
                test_mode=self.test_mode,
                wearer_status=case.wearer_status,
            ).text,
            lambda: f"Approve a phone call to a hospital for {settings.wearer_name}? ({alert.describe()})",
        )
        ok, approval = self._safely(
            lambda: self.interaction.ask_approval(
                approval_prompt,
                hospitals,
                settings.approval_seconds,
            )
        )
        if not ok:
            note(steps["get_approval"], "failed", approval)
            case.state.approval = "failed"
        elif approval is None:
            note(steps["get_approval"], "failed", f"no answer in {settings.approval_seconds:.0f} s; no call will be made")
            case.state.approval = "timeout"
        elif not approval.approved:
            note(steps["get_approval"], "done", "refused" + (f": {approval.note}" if approval.note else ""))
            case.state.approval = "refused"
        elif approval.hospital not in hospitals:
            note(steps["get_approval"], "failed", "the chosen hospital was not in the offered list")
            case.state.approval = "invalid"
        else:
            case.chosen = approval.hospital
            result.hospital = case.chosen
            changed = " (changed by the person)" if case.chosen != hospitals[0] else ""
            note(steps["get_approval"], "done", f"approved: {case.chosen.name}{changed}")
            case.state.approval = "approved"

    def _call_hospital(self, alert: AlertInfo, case: "_Case", steps, note) -> None:
        settings, chosen = case.settings, case.chosen
        # call with the token that proves approval (only a person's approval leads here)
        token = issue_token(chosen, self.clock())
        script = self._compose(
            lambda: self.assistant.briefing(
                alert,
                settings.location,
                chosen,
                audience="hospital",
                test_mode=self.test_mode,
                wearer_status=case.wearer_status,
            ).text,
            lambda: build_call_script(settings.wearer_name, alert.describe(), settings.location, chosen, self.test_mode),
        )
        ok, placed = self._safely(lambda: self.caller.call(chosen, script, token))
        if not ok:
            note(steps["call_hospital"], "failed", placed)
            case.state.call = "failed"
        else:
            note(steps["call_hospital"], "done", f"call placed to {chosen.name}")
            case.state.call = "placed"

    @staticmethod
    def _finish(result: CaseResult, case: "_Case", note) -> CaseResult:
        """The outcome is decided by code from what actually happened, never by the planner."""
        state = case.state
        if state.wearer == "dismissed":
            outcome, reason = Outcome.DISMISSED, "alert cancelled by the wearer"
        elif state.call == "placed":
            outcome, reason = Outcome.HOSPITAL_CALLED, ""
        elif state.call == "failed":
            outcome, reason = Outcome.CALL_FAILED, ""
        elif state.approval == "timeout":
            outcome, reason = Outcome.APPROVAL_TIMEOUT, "no approval; no call"
        elif state.approval == "refused":
            outcome, reason = Outcome.NOT_APPROVED, "approval refused; no call"
        elif state.approval == "invalid":
            outcome, reason = Outcome.NOT_APPROVED, "invalid choice; no call"
        elif state.approval == "failed":
            outcome, reason = Outcome.NOT_APPROVED, "approval could not be asked; no call"
        elif state.searches and not state.hospitals_found:
            outcome, reason = Outcome.NO_HOSPITAL, "no hospital to approve; a person must call the emergency number"
        else:  # should not happen: the loop guard ended the case early
            outcome, reason = Outcome.NOT_APPROVED, "case ended before approval; no call"
        for step in result.plan:
            if step.status == "pending":
                note(step, "skipped", reason)
        result.outcome = outcome
        return result

    def _text_contacts(
        self,
        alert: AlertInfo,
        step: Step,
        note,
        settings: Settings,
        hospital: Hospital | None,
        wearer_status: str,
    ) -> int:
        text = self._compose(
            lambda: self.assistant.briefing(
                alert,
                settings.location,
                hospital,
                audience="contacts",
                test_mode=self.test_mode,
                wearer_status=wearer_status,
            ).text,
            lambda: build_sms(
                settings.wearer_name,
                alert.describe(),
                alert.time.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                settings.location,
                self.test_mode,
            ),
        )
        sent, problems = 0, []
        for contact in settings.contacts:
            ok, answer = self._safely(lambda c=contact: self.sms.send(c, text))
            if ok:
                sent += 1
            else:
                problems.append(answer)
        total = len(settings.contacts)
        detail = f"{sent} of {total} sent" + ("; " + "; ".join(problems) if problems else "")
        note(step, "failed" if sent == 0 else "done", detail)
        return sent

    def _compose(self, with_assistant: Callable[[], str], template: Callable[[], str]) -> str:
        """Text from the assistant if there is one, else the fixed template. A broken assistant
        must never stop the emergency plan, so any error falls back to the template."""
        if self.assistant is not None:
            try:
                text = with_assistant()
                if isinstance(text, str) and text.strip():
                    return text
            except Exception:
                pass
        return template()

    @staticmethod
    def _safely(action: Callable) -> tuple[bool, object]:
        """Run a tool. Returns (True, answer) or (False, short problem text). A failure is never
        raised, so one broken tool cannot stop the rest of the emergency plan."""
        try:
            return True, action()
        except ToolError as error:
            return False, str(error)
        except Exception as error:  # a bug in a tool: record its kind and carry on
            return False, f"unexpected error: {type(error).__name__}"


def write_case(result: CaseResult, alert: AlertInfo, path: Path = LOG_PATH) -> None:
    """Append one line per case to the audit log. It holds no phone numbers or names."""
    record = {
        "case_id": result.case_id,
        "alert_time": alert.time.isoformat(),
        "alert": alert.describe(),
        "safe_range": list(alert.safe_range) if alert.safe_range is not None else None,
        "outcome": result.outcome.value,
        "hospital": result.hospital.name if result.hospital else None,
        "sms_sent": result.sms_sent,
        "plan": [
            {"step": s.name, "tool": s.tool, "status": s.status, "detail": s.detail} for s in result.plan
        ],
        "events": [
            {"time": e.time.isoformat(), "step": e.step, "status": e.status, "detail": e.detail}
            for e in result.events
        ],
        "planner": result.planner,
        "proposed_plan": result.proposed_plan,
        "decisions": [
            {"action": d.action, "source": d.source, "reason": d.reason} for d in result.decisions
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
