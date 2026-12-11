"""How the agent talks to people: the wearer (countdown) and the approver (hospital call).

The agent only knows the Interaction interface. Tests use ScriptedInteraction, the terminal demo
uses ConsoleInteraction, and the real app will plug in its own (the backend's approval page).
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from typing import Protocol

from ai_agent.models import Hospital

DISMISS_REASONS = {
    "1": "I am fine",
    "2": "I was exercising",
    "3": "The reading was wrong",
    "4": "Other",
}


@dataclass(frozen=True)
class UserResponse:
    """The wearer answered during the countdown."""

    kind: str  # "dismiss" (cancel the alert) or "need_help" (do not wait any longer)
    reason: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("dismiss", "need_help"):
            raise ValueError("kind must be 'dismiss' or 'need_help'")
        if self.kind == "dismiss" and not self.reason.strip():
            raise ValueError("dismissing an alert needs a reason")


@dataclass(frozen=True)
class ApprovalResult:
    """A person's answer about the hospital call."""

    approved: bool
    hospital: Hospital | None = None  # the chosen one, must be one of those offered
    note: str = ""

    def __post_init__(self) -> None:
        if self.approved and self.hospital is None:
            raise ValueError("an approval must name the hospital")


class Interaction(Protocol):
    def ask_wearer(self, text: str, seconds: float) -> UserResponse | None:
        """Show the countdown. None means nobody answered in time."""

    def ask_approval(self, text: str, hospitals: list[Hospital], seconds: float) -> ApprovalResult | None:
        """Ask a person to approve (and optionally change) the hospital. None means no answer in time."""


@dataclass
class ScriptedInteraction:
    """Answers prepared in advance, for tests and demos. Also records what it was asked.

    approval: a fixed answer. approve_number: instead, approve the Nth hospital offered (1 = nearest).
    With neither, nobody answers the approval question in time.
    """

    wearer: UserResponse | None = None
    approval: ApprovalResult | None = None
    approve_number: int | None = None
    asked: list[str] = field(default_factory=list)

    def ask_wearer(self, text: str, seconds: float) -> UserResponse | None:
        self.asked.append("wearer")
        return self.wearer

    def ask_approval(self, text: str, hospitals: list[Hospital], seconds: float) -> ApprovalResult | None:
        self.asked.append("approval")
        if self.approval is not None:
            return self.approval
        if self.approve_number is not None:
            return ApprovalResult(True, hospitals[self.approve_number - 1])
        return None


_reader: tuple[threading.Thread, queue.Queue] | None = None  # the one pending input() call


def _timed_input(prompt: str, seconds: float) -> str | None:
    """input() that gives up after some seconds.

    Only one input() is ever waiting. A question that timed out leaves it in place and the next
    question uses it, so the old question cannot swallow the new answer. A line typed before the
    new question appeared is thrown away: it must never approve anything.
    """
    global _reader
    if _reader is not None:
        thread, answers = _reader
        if not answers.empty() or not thread.is_alive():
            _reader = None
    if _reader is None:
        answers = queue.Queue()

        def read(box: queue.Queue = answers) -> None:
            try:
                box.put(input())
            except EOFError:
                pass

        _reader = (threading.Thread(target=read, daemon=True), answers)
        _reader[0].start()
    print(prompt, end="", flush=True)
    try:
        answer = _reader[1].get(timeout=seconds)
    except queue.Empty:
        return None
    _reader = None
    return answer


class ConsoleInteraction:
    """Questions in the terminal, with a time limit."""

    def ask_wearer(self, text: str, seconds: float) -> UserResponse | None:
        print(f"\n!! {text}")
        print(f"   You have {seconds:.0f} s. Press Enter to ask for help now, or choose a reason to cancel:")
        for key, label in DISMISS_REASONS.items():
            print(f"     {key} = cancel: {label}")
        answer = _timed_input("   > ", seconds)
        if answer is None:
            return None
        answer = answer.strip()
        if answer in DISMISS_REASONS:
            return UserResponse("dismiss", DISMISS_REASONS[answer])
        return UserResponse("need_help")

    def ask_approval(self, text: str, hospitals: list[Hospital], seconds: float) -> ApprovalResult | None:
        print(f"\n!! {text}")
        for number, hospital in enumerate(hospitals, start=1):
            flag = {True: "emergency dept", False: "no emergency dept", None: "emergency info missing"}[hospital.emergency]
            print(f"     {number} = {hospital.name}  ({hospital.distance_km} km, {flag})")
        print(f"   You have {seconds:.0f} s. Type the number to approve the call, or n to refuse:")
        answer = _timed_input("   > ", seconds)
        if answer is None:
            return None
        answer = answer.strip().lower()
        if answer.isdigit() and 1 <= int(answer) <= len(hospitals):
            return ApprovalResult(True, hospitals[int(answer) - 1])
        return ApprovalResult(False, note="refused or invalid answer")
