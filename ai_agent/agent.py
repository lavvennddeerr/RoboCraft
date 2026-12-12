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
from ai_agent.settings import Settings
from ai_agent.tools import (
    HospitalCaller,
    HospitalFinder,
    SmsSender,
    build_call_script,
    build_sms,
)

LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "cases.jsonl"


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
    ) -> None:
        self.finder, self.sms, self.caller = finder, sms, caller
        self.interaction, self.settings = interaction, settings
        self.test_mode = test_mode  # messages say they are tests. Keep True until a real deployment.
        self.clock = clock
        self.assistant = assistant
        self.location_provider = location_provider

    def handle(self, alert: AlertInfo) -> CaseResult:
        settings = self.settings
        plan = make_plan(bool(settings.contacts))
        steps = {step.name: step for step in plan}
        events: list[Event] = []
        result = CaseResult(uuid.uuid4().hex[:8], Outcome.NOT_APPROVED, plan, events)

        def note(step: Step, status: str, detail: str = "") -> None:
            step.status, step.detail = status, detail
            events.append(Event(self.clock(), step.name, status, detail))

        def stop(outcome: Outcome, reason: str) -> CaseResult:
            for step in plan:
                if step.status == "pending":
                    note(step, "skipped", reason)
            result.outcome = outcome
            return result

        # 1. warn the wearer
        check_in = self._compose(
            lambda: self.assistant.contextualize_alert(alert).text,
            lambda: f"Possible emergency: {alert.describe()}. Cancel if you are fine.",
        )
        ok, response = self._safely(
            lambda: self.interaction.ask_wearer(
                check_in, settings.countdown_seconds
            )
        )
        if not ok:  # the countdown itself failed; that is NOT "the wearer is fine", so carry on
            note(steps["warn_wearer"], "failed", response)
            wearer_status = "wearer check-in unavailable"
        elif response is None:
            note(steps["warn_wearer"], "done", f"no answer in {settings.countdown_seconds:.0f} s")
            wearer_status = "no response during check-in"
        elif response.kind == "dismiss":
            note(steps["warn_wearer"], "done", f"wearer cancelled: {response.reason}")
            return stop(Outcome.DISMISSED, "alert cancelled by the wearer")
        else:
            note(steps["warn_wearer"], "done", "wearer asked for help")
            wearer_status = "wearer requested help"

        # Refresh the location after the wearer check-in; browser GPS may have changed.
        if self.location_provider is not None:
            ok, fresh = self._safely(self.location_provider)
            if ok and isinstance(fresh, Location):
                settings = replace(settings, location=fresh)

        # Find hospitals before composing the contact briefing so it can include the nearest result.
        ok, found = self._safely(lambda: self.finder.find(settings.location, limit=5))
        if not ok or not found:
            note(steps["find_hospitals"], "failed", found if not ok else "the map service returned no hospital")
            hospitals: list[Hospital] = []
        else:
            hospitals = found
            note(steps["find_hospitals"], "done", f"{len(hospitals)} found, nearest: {hospitals[0].name} ({hospitals[0].distance_km} km)")

        # Notify contacts even if the map lookup failed.
        if steps["text_contacts"].status == "pending":
            result.sms_sent = self._text_contacts(
                alert,
                steps["text_contacts"],
                note,
                settings,
                hospitals[0] if hospitals else None,
                wearer_status,
            )
        if not ok or not found:
            return stop(Outcome.NO_HOSPITAL, "no hospital to approve; a person must call the emergency number")

        # 4. a person approves
        approval_prompt = self._compose(
            lambda: self.assistant.briefing(
                alert,
                settings.location,
                hospitals[0],
                audience="approval",
                test_mode=self.test_mode,
                wearer_status=wearer_status,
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
            return stop(Outcome.NOT_APPROVED, "approval could not be asked; no call")
        if approval is None:
            note(steps["get_approval"], "failed", f"no answer in {settings.approval_seconds:.0f} s; no call will be made")
            return stop(Outcome.APPROVAL_TIMEOUT, "no approval; no call")
        if not approval.approved:
            note(steps["get_approval"], "done", "refused" + (f": {approval.note}" if approval.note else ""))
            return stop(Outcome.NOT_APPROVED, "approval refused; no call")
        if approval.hospital not in hospitals:
            note(steps["get_approval"], "failed", "the chosen hospital was not in the offered list")
            return stop(Outcome.NOT_APPROVED, "invalid choice; no call")
        chosen = approval.hospital
        result.hospital = chosen
        changed = " (changed by the person)" if chosen != hospitals[0] else ""
        note(steps["get_approval"], "done", f"approved: {chosen.name}{changed}")

        # 5. call the hospital, with the token that proves approval
        token = issue_token(chosen, self.clock())
        script = self._compose(
            lambda: self.assistant.briefing(
                alert,
                settings.location,
                chosen,
                audience="hospital",
                test_mode=self.test_mode,
                wearer_status=wearer_status,
            ).text,
            lambda: build_call_script(settings.wearer_name, alert.describe(), settings.location, chosen, self.test_mode),
        )
        ok, placed = self._safely(lambda: self.caller.call(chosen, script, token))
        if not ok:
            note(steps["call_hospital"], "failed", placed)
            result.outcome = Outcome.CALL_FAILED
        else:
            note(steps["call_hospital"], "done", f"call placed to {chosen.name}")
            result.outcome = Outcome.HOSPITAL_CALLED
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
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
