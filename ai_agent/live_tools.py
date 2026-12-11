"""Real tools added next to tools.py.

- RetryingFinder   : tries the public map service again when it is busy. Never invents hospitals.
- NtfyNotifier     : REAL push notification through ntfy.sh (no account, no key).
- TwilioTestCaller : REAL voice call to the TEAM'S test phone. It never dials a hospital.
"""

from __future__ import annotations

import json
import os
import secrets
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Mapping
from xml.sax.saxutils import escape

from ai_agent.approval import ApprovalToken, require_token
from ai_agent.models import Contact, Hospital, Location, ToolError, mask_phone
from ai_agent.tools import USER_AGENT, HospitalFinder


@dataclass
class RetryingFinder:
    """Retries a busy map service, and reuses a real answer for the same place during one run."""

    inner: HospitalFinder
    waits: tuple[float, ...] = (3.0, 8.0)
    sleep: Callable[[float], None] = time.sleep
    _answers: dict = field(default_factory=dict, repr=False)

    def find(self, location: Location, limit: int = 5) -> list[Hospital]:
        key = (location.lat, location.lon, limit)
        if key not in self._answers:
            for wait in self.waits:
                try:
                    self._answers[key] = self.inner.find(location, limit)
                    break
                except ToolError:
                    self.sleep(wait)
            else:  # last try: if it fails too, the agent is told
                self._answers[key] = self.inner.find(location, limit)
        return list(self._answers[key])


def _post(url: str, body: bytes, headers: Mapping[str, str]) -> bytes:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=15) as response:
        return response.read()


class NtfyNotifier:
    """REAL notification: anyone who opens the topic's web page sees it arrive.

    The topic is public to whoever knows its name, so only test data may go through it.
    """

    def __init__(self, topic: str | None = None, post: Callable = _post) -> None:
        self.topic = topic or f"apex-robocraft-{secrets.token_hex(6)}"
        self._post = post

    @property
    def url(self) -> str:
        return f"https://ntfy.sh/{self.topic}"

    def send(self, contact: Contact, text: str) -> str:
        headers = {"Title": "RoboCraft TEST alert", "Priority": "high", "User-Agent": USER_AGENT}
        try:
            return str(json.loads(self._post(self.url, text.encode("utf-8"), headers))["id"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ToolError(f"ntfy notification failed ({type(error).__name__})") from None


class TwilioTestCaller:
    """REAL Twilio voice call to HOSPITAL_TEST_NUMBER, a team phone that plays the hospital.

    The hospital's own phone number is never used. A valid approval token is required.
    """

    REQUIRED = ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER", "HOSPITAL_TEST_NUMBER")

    def __init__(self, env: Mapping[str, str] = os.environ, client=None) -> None:
        missing = [key for key in self.REQUIRED if not env.get(key)]
        if missing:
            raise ToolError("missing in .env: " + ", ".join(missing))
        if client is None:
            from twilio.rest import Client  # imported here so the other tools work without Twilio

            client = Client(env["TWILIO_ACCOUNT_SID"], env["TWILIO_AUTH_TOKEN"])
        self._client = client
        self._from = env["TWILIO_FROM_NUMBER"]
        self._to = env["HOSPITAL_TEST_NUMBER"]
        self.calls: list[tuple[Hospital, str]] = []

    def call(self, hospital: Hospital, script: str, token: ApprovalToken) -> str:
        require_token(token, hospital)
        twiml = f'<Response><Say loop="2">{escape(script)}</Say></Response>'
        try:
            placed = self._client.calls.create(to=self._to, from_=self._from, twiml=twiml)
        except Exception as error:  # the error text can contain the number, so keep only its kind
            code = getattr(error, "code", None)
            raise ToolError(
                f"call to {mask_phone(self._to)} failed ({type(error).__name__}"
                f"{', code ' + str(code) if code else ''})"
            ) from None
        self.calls.append((hospital, script))
        return str(placed.sid)
