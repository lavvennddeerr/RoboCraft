"""Approval from a phone, through ntfy.sh. No account, no key.

- NtfyApproval      : a notification with buttons; a contact approves or refuses the call.
- NtfyHospitalAlert : stands in for the hospital call when no phone call is configured.

Whoever knows the topic name can read and answer, so this is for a prototype with test data.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from typing import Callable

from ai_agent.approval import ApprovalToken, require_token
from ai_agent.interaction import ApprovalResult, ConsoleInteraction, UserResponse
from ai_agent.live_tools import _get, _post
from ai_agent.models import Hospital, ToolError
from ai_agent.tools import USER_AGENT

SERVER = "https://ntfy.sh"
BUTTONS = 2  # ntfy allows three buttons: two hospitals and "do not call"
POLL_SECONDS = 3
MAX_CHOICES = 5  # hospitals offered on the phone, one notification (and one button) each
ORDER_GAP_SECONDS = 1.1  # ntfy times are whole seconds; this keeps the notifications in order


def _emergency_tag(hospital: Hospital) -> str:
    return {True: ", emergency department", False: ", no emergency department"}.get(
        hospital.emergency, ""
    )


def without_location(text: str) -> str:
    """Remove coordinates and map links before text goes to a PUBLIC ntfy topic.

    The location may be the wearer's real browser GPS. It is sent only by SMS, which is private.
    """
    lines = [line for line in text.splitlines() if not line.strip().lower().startswith("location:")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"https?://\S*openstreetmap\S*", "[map link sent by SMS only]", cleaned)
    cleaned = re.sub(r"-?\d{1,3}\.\d{3,},\s*-?\d{1,3}\.\d{3,}", "[location sent by SMS only]", cleaned)
    return cleaned


def _reply_button(reply: str, label: str, answer: str) -> dict:
    return {
        "action": "http", "label": label, "url": f"{SERVER}/{reply}",
        "method": "POST", "body": answer, "clear": True,
    }


def _read_reply(get: Callable, reply: str, count: int) -> str | None:
    """The first valid button press on the reply topic ("no" or a hospital number), or None."""
    valid = {"no", *(str(number) for number in range(count))}
    try:
        for line in get(f"{SERVER}/{reply}/json?poll=1").splitlines():
            message = json.loads(line)
            if message.get("event") == "message" and message.get("message") in valid:
                return message["message"]
    except (OSError, ValueError, AttributeError):
        pass  # try again at the next poll
    return None


class NtfyApprovalRequest:
    """Asks an emergency contact, on their phone, to choose a hospital to call or to refuse.

    Each hospital arrives as its own notification with a "Call" button, so the contact can pick
    any of the hospitals found, not only the nearest. One more notification holds "Do not call".
    """

    def __init__(
        self,
        topic: str,
        post: Callable = _post,
        get: Callable = _get,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.topic = topic
        self._post, self._get, self._sleep = post, get, sleep
        self._reply: str | None = None
        self._count = 0

    @property
    def url(self) -> str:
        return f"{SERVER}/{self.topic}"

    def publish(self, summary: str, hospitals: list[Hospital], location_text: str = "") -> None:
        """Send the request. Raises ToolError if ntfy cannot be reached.

        location_text: the wearer's location line, written by the caller (a map link only with
        the wearer's consent, otherwise why there is none). Coordinates in the summary itself are
        always removed.
        """
        self._reply = f"apex-reply-{secrets.token_hex(8)}"  # new each time: old buttons do nothing
        offered = hospitals[:MAX_CHOICES]
        self._count = len(offered)
        # ntfy lists the newest message first, but its times are whole seconds: messages sent in
        # the same second can appear in any order. Send the hospitals last-to-first, then the
        # summary, ORDER_GAP_SECONDS apart, so the phone shows the summary on top followed by
        # hospital 1, 2, 3 ...
        for position, number in enumerate(reversed(range(len(offered)))):
            if position:
                self._sleep(ORDER_GAP_SECONDS)
            hospital = offered[number]
            _publish(
                self._post, self.topic,
                f"Hospital {number + 1}: {hospital.name}",
                f"{hospital.distance_km} km from the wearer{_emergency_tag(hospital)}.\n"
                "Press ✓ Call to approve a call to THIS hospital.",
                [_reply_button(self._reply, f"✓ Call hospital {number + 1}", str(number))],
            )
        if offered:
            self._sleep(ORDER_GAP_SECONDS)
            listing = "\n".join(
                f"{number}. {hospital.name} ({hospital.distance_km} km{_emergency_tag(hospital)})"
                for number, hospital in enumerate(offered, start=1)
            )
            choose = (
                f"\n\nNearest {len(offered)} hospitals:\n{listing}\n\n"
                "Each hospital has its own notification under this one with a ✓ Call button. "
                "Press ✓ on the one to call, or refuse here. Nothing is called without your answer."
            )
        else:
            choose = "\n\nNo hospital was found nearby. Refuse here, or wait. Nothing is called."
        location = f"\n{location_text}" if location_text else ""
        _publish(
            self._post, self.topic, "APPROVAL NEEDED: hospital call",
            f"{without_location(summary)}{location}{choose}",
            [_reply_button(self._reply, "✗ Do not call", "no")],
        )

    def poll(self) -> int | str | None:
        """The contact's answer so far: a hospital index, "no", or None (no answer yet)."""
        if self._reply is None:
            return None
        answer = _read_reply(self._get, self._reply, self._count)
        if answer is None or answer == "no":
            return answer
        return int(answer)

    def confirm(self, text: str) -> None:
        try:
            _publish(self._post, self.topic, "Answer received", text)
        except ToolError:
            pass  # the answer is already in hand


def _publish(post: Callable, topic: str, title: str, message: str, actions: list | None = None) -> None:
    payload = {"topic": topic, "title": title, "message": message, "priority": 5}
    if actions:
        payload["actions"] = actions
    try:
        post(SERVER + "/", json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json", "User-Agent": USER_AGENT})
    except OSError as error:
        raise ToolError(f"ntfy publish failed ({type(error).__name__})") from None


class NtfyApproval:
    """The wearer answers at the watch (the terminal). A contact approves from the notification."""

    def __init__(
        self,
        topic: str,
        wearer: ConsoleInteraction | None = None,
        post: Callable = _post,
        get: Callable = _get,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.topic = topic
        self.wearer = wearer or ConsoleInteraction()
        self._post, self._get, self.clock, self.sleep = post, get, clock, sleep

    def ask_wearer(self, text: str, seconds: float) -> UserResponse | None:
        return self.wearer.ask_wearer(text, seconds)

    def ask_approval(self, text: str, hospitals: list[Hospital], seconds: float) -> ApprovalResult | None:
        reply = f"apex-reply-{secrets.token_hex(8)}"  # new each time, so old buttons do nothing
        offered = hospitals[:BUTTONS]

        def button(label: str, answer: str) -> dict:
            return {"action": "http", "label": label, "url": f"{SERVER}/{reply}", "method": "POST", "body": answer, "clear": True}

        actions = [button(f"Call {number + 1}", str(number)) for number in range(len(offered))]
        actions.append(button("Do not call", "no"))
        choices = "\n".join(f"{n}. {h.name} ({h.distance_km} km)" for n, h in enumerate(offered, start=1))
        _publish(self._post, self.topic, "APPROVAL NEEDED", f"{text}\n{choices}", actions)

        print(f"\n!! APPROVAL NEEDED: {text}")
        print("   " + choices.replace("\n", "\n   "))
        print(f"   Press a button in the notification. Waiting up to {seconds:.0f} s ...")

        deadline = self.clock() + seconds
        while self.clock() < deadline:
            answer = self._read(reply, len(offered))
            if answer == "no":
                self._confirm("Refused. No call will be made.")
                return ApprovalResult(False, note="a contact refused from the notification")
            if answer is not None:
                chosen = offered[int(answer)]
                self._confirm(f"Approved: {chosen.name}")
                return ApprovalResult(True, chosen)
            self.sleep(POLL_SECONDS)
        return None

    def _read(self, reply: str, count: int) -> str | None:
        """The first valid button press on the reply topic, or None."""
        return _read_reply(self._get, reply, count)

    def _confirm(self, text: str) -> None:
        try:
            _publish(self._post, self.topic, "Answer received", text)
        except ToolError:
            pass  # the answer is already in hand


class NtfyHospitalAlert:
    """A REAL maximum-priority notification to a 'hospital' page that a team phone watches.

    It is NOT a phone call, and no hospital receives it.
    """

    def __init__(self, topic: str, post: Callable = _post) -> None:
        self.topic = f"{topic[:55]}-hospital"
        self._post = post
        self.calls: list[tuple[Hospital, str]] = []

    @property
    def url(self) -> str:
        return f"{SERVER}/{self.topic}"

    def call(self, hospital: Hospital, script: str, token: ApprovalToken) -> str:
        require_token(token, hospital)
        _publish(self._post, self.topic, "HOSPITAL ALERT (test)", script)
        self.calls.append((hospital, script))
        return "published"
