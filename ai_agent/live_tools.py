"""Real tools added next to tools.py.

- RetryingFinder   : tries the public map service again when it is busy. Never invents hospitals.
- NominatimFinder  : second REAL OpenStreetMap service, used by FallbackFinder when the first fails.
- NtfyNotifier     : REAL push notification through ntfy.sh (no account, no key).
- TwilioTestCaller : REAL voice call to the TEAM'S test phone. It never dials a hospital.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Mapping
from xml.sax.saxutils import escape

from ai_agent.approval import ApprovalToken, require_token
from ai_agent.models import Contact, Hospital, Location, ToolError, haversine_km, mask_phone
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


NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=15) as response:
        return response.read()


@dataclass
class NominatimFinder:
    """The same OpenStreetMap data through a different public server."""

    radius_km: float = 10.0
    get: Callable[[str], bytes] = _get

    def find(self, location: Location, limit: int = 5) -> list[Hospital]:
        dlat = self.radius_km / 111.0
        dlon = self.radius_km / (111.0 * max(math.cos(math.radians(location.lat)), 0.1))
        query = urllib.parse.urlencode({
            "q": "[hospital]", "format": "jsonv2", "bounded": 1, "limit": 40,
            "extratags": 1, "accept-language": "en",
            "viewbox": f"{location.lon - dlon},{location.lat + dlat},{location.lon + dlon},{location.lat - dlat}",
        })
        try:
            rows = json.loads(self.get(f"{NOMINATIM_URL}?{query}"))
            found = [self._hospital(row, location) for row in rows if row.get("type") == "hospital"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise ToolError(f"second map service failed ({type(error).__name__})") from None
        unique: list[Hospital] = []
        for hospital in sorted(found, key=lambda h: h.distance_km):
            if not any(
                hospital.name == kept.name and haversine_km(hospital.lat, hospital.lon, kept.lat, kept.lon) < 0.3
                for kept in unique
            ):
                unique.append(hospital)
        if not unique:
            raise ToolError("second map service found no hospital")
        return unique[:limit]

    @staticmethod
    def _hospital(row: Mapping, location: Location) -> Hospital:
        tags = row.get("extratags") or {}
        lat, lon = float(row["lat"]), float(row["lon"])
        return Hospital(
            name=row.get("name") or str(row.get("display_name", "Unnamed hospital")).split(",")[0],
            lat=lat,
            lon=lon,
            distance_km=round(haversine_km(location.lat, location.lon, lat, lon), 2),
            phone=tags.get("phone") or tags.get("contact:phone"),
            emergency={"yes": True, "no": False}.get(str(tags.get("emergency", "")).lower()),
        )


@dataclass
class FallbackFinder:
    """Asks each REAL map service in turn."""

    finders: tuple[HospitalFinder, ...]

    def find(self, location: Location, limit: int = 5) -> list[Hospital]:
        problems = []
        for finder in self.finders:
            try:
                return finder.find(location, limit)
            except ToolError as error:
                problems.append(str(error))
        raise ToolError("; ".join(problems))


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


# A Twilio trial account may only place calls that use one of Twilio's sample instructions
# (https://www.twilio.com/docs/usage/trials/try-out-voice); inline TwiML is refused (error 400).
TRIAL_VOICE_TEMPLATE_URL = "https://webhooks.twilio.com/v1/Voice/Template/voice_text_to_speech"


# Twilio errors about the From number: 21210 "From not verified", 21212 "invalid From".
TRIAL_FROM_ERRORS = (21210, 21212)


def trial_mode(env: Mapping[str, str]) -> bool:
    """TWILIO_TRIAL_MODE=true in .env: the account is a Twilio trial."""
    return (env.get("TWILIO_TRIAL_MODE") or "").strip().lower() == "true"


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
        self.trial = trial_mode(env)
        self.calls: list[tuple[Hospital, str]] = []

    def call(self, hospital: Hospital, script: str, token: ApprovalToken) -> str:
        require_token(token, hospital)
        if self.trial:
            # A Twilio trial accepts only its own sample instructions, so the phone plays
            # Twilio's message, not our script (our script stays in the case log and on the page).
            instructions = {"url": TRIAL_VOICE_TEMPLATE_URL}
        else:
            instructions = {
                "twiml": f'<Response><Say loop="2">{escape(speakable(script))}</Say></Response>'
            }
        try:
            try:
                placed = self._client.calls.create(to=self._to, from_=self._from, **instructions)
            except Exception as error:
                # Twilio's trial page does not list From and says trial numbers can vary. If the
                # trial refuses our From, send the same request once without it; a refused
                # request rings nobody, so this is still at most one call.
                if not (self.trial and getattr(error, "code", None) in TRIAL_FROM_ERRORS):
                    raise
                from twilio.base import values

                placed = self._client.calls.create(to=self._to, from_=values.unset, **instructions)
        except Exception as error:  # the error text can contain the number, so keep only its kind
            code = getattr(error, "code", None)
            raise ToolError(
                f"call to {mask_phone(self._to)} failed ({type(error).__name__}"
                f"{', code ' + str(code) if code else ''})"
            ) from None
        self.calls.append((hospital, script))
        return str(placed.sid)


_GSM_REPLACEMENTS = {"→": "->", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "•": "-"}


def sms_safe(text: str) -> str:
    """Plain characters only: one arrow or dash turns a whole SMS into Unicode, which splits it
    into more (paid) parts."""
    for fancy, plain in _GSM_REPLACEMENTS.items():
        text = text.replace(fancy, plain)
    return text


def speakable(text: str) -> str:
    """Text for a voice call: links removed and symbols spoken as words."""
    text = re.sub(r"https?://\S+", "", text)
    text = text.replace("→", ",").replace("–", " to ").replace("—", ",")
    return " ".join(text.split())


def spoken_alert(text: str) -> str:
    """The alert as it should be read aloud on a phone call: no links, no coordinates."""
    kept = []
    for line in text.splitlines():
        lowered = line.strip().lower()
        if not lowered or lowered.startswith(("location:", "approve or refuse")):
            continue
        kept.append(speakable(line))
    return (
        "This is an automatic alert from the Live Guard smartwatch prototype. "
        + " ".join(kept)
        + " Check your text messages for the location, and approve or refuse the hospital call."
    )


class TwilioVoiceAlert:
    """REAL Twilio voice call to the emergency contact that reads the alert aloud.

    It rings any phone, even without apps or internet. It only informs: the hospital choice is
    made through the link in the SMS. A Twilio trial account can only call verified numbers.
    """

    REQUIRED = ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER")

    def __init__(self, env: Mapping[str, str] = os.environ, client=None) -> None:
        missing = [key for key in self.REQUIRED if not env.get(key)]
        if missing:
            raise ToolError("missing in .env: " + ", ".join(missing))
        if client is None:
            from twilio.rest import Client  # imported here so the other tools work without Twilio

            client = Client(env["TWILIO_ACCOUNT_SID"], env["TWILIO_AUTH_TOKEN"])
        self._client = client
        self._from = env["TWILIO_FROM_NUMBER"]

    def send(self, contact: Contact, text: str) -> str:
        twiml = f'<Response><Say loop="2">{escape(spoken_alert(text))}</Say></Response>'
        try:
            placed = self._client.calls.create(to=contact.phone, from_=self._from, twiml=twiml)
        except Exception as error:  # the error text can contain the number, so keep only its kind
            code = getattr(error, "code", None)
            raise ToolError(
                f"call to {mask_phone(contact.phone)} failed ({type(error).__name__}"
                f"{', code ' + str(code) if code else ''})"
            ) from None
        return str(placed.sid)


LIVE_LOCATION_SOURCES = ("browser_gps", "watch")
CONFIGURED_LOCATION_NOTE = "موقع محدد مسبقاً، وليس مباشراً"


def location_line(location: Location) -> str:
    """The plain-text map line for the contact's ntfy alert (only with the wearer's consent)."""
    lat, lon = f"{location.lat:.5f}", f"{location.lon:.5f}"
    line = (
        "Location shared by the wearer: "
        f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=17/{lat}/{lon}"
    )
    if location.source not in LIVE_LOCATION_SOURCES:
        line += f"\n{CONFIGURED_LOCATION_NOTE}"
    return line


class ContactAlertSender:
    """Tells an emergency contact on every phone channel at once, with ntfy as the last resort.

    - SMS and a voice call are both tried: either one reaching the phone is enough, and neither
      needs an app. The SMS is private, so it carries the full message (location included).
    - Only if no phone channel worked, the alert goes to ntfy. The topic is public, so that copy
      has the location removed.
    `footer` is added to written messages, for example the link where the contact approves the
    hospital call.
    `shared_location`: called when the ntfy alert is written; it returns a map line ONLY when the
    wearer ticked the consent box on the page (see location_line), else None and the alert stays
    exactly as before.
    """

    def __init__(
        self,
        sms=None,
        ntfy: "NtfyNotifier | None" = None,
        footer: str = "",
        voice=None,
        shared_location: Callable[[], str | None] | None = None,
    ) -> None:
        if sms is None and ntfy is None and voice is None:
            raise ValueError("at least one channel is needed")
        self.sms, self.ntfy, self.footer, self.voice = sms, ntfy, footer, voice
        self.shared_location = shared_location
        self.sent: list[tuple[str, str]] = []  # (channel, id): what actually went out

    @property
    def channels(self) -> str:
        names = [
            name for name, channel in (("SMS", self.sms), ("call", self.voice), ("ntfy", self.ntfy))
            if channel is not None
        ]
        return " + ".join(names)

    def send(self, contact: Contact, text: str) -> str:
        problems, reached = [], []
        for name, channel, message in (
            ("sms", self.sms, sms_safe(text + self.footer)),
            ("call", self.voice, text),
        ):
            if channel is None:
                continue
            try:
                reached.append(f"{name}:{channel.send(contact, message)}")
                self.sent.append((name, reached[-1].split(":", 1)[1]))
            except ToolError as error:
                problems.append(str(error))
        if reached:
            return ", ".join(reached)
        if self.ntfy is not None:
            from ai_agent.ntfy_approval import without_location

            shared = self.shared_location() if self.shared_location is not None else None
            location = f"\n\n{shared}" if shared else ""
            try:
                message_id = self.ntfy.send(contact, without_location(text) + location + self.footer)
                self.sent.append(("ntfy", message_id))
                return f"ntfy:{message_id}"
            except ToolError as error:
                problems.append(str(error))
        raise ToolError("; ".join(problems))
