"""The agent's tools. Each one is small and can be replaced, so tests can use fakes.

- HospitalFinder  : OpenStreetMapFinder (real, free, no key) or SampleHospitalFinder (FAKE data,
                    offline tests and demos only).
- SmsSender       : TwilioSmsSender (real) or DryRunSmsSender (records, sends nothing).
- HospitalCaller  : DryRunCaller only for now. A real call comes later and must also check the
                    approval token (approval.require_token).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol

from ai_agent.approval import ApprovalToken, require_token
from ai_agent.models import Contact, Hospital, Location, ToolError, haversine_km, mask_phone

# ---- hospitals --------------------------------------------------------------------------------

OVERPASS_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
# The Overpass servers ask clients to say who they are.
USER_AGENT = "RoboCraft-APEX-competition-prototype/1.0 (student project; not for real emergencies)"
SEARCH_RADII_KM = (5, 15, 40)  # widen the search until something is found
DUPLICATE_KM = 0.3  # a hospital mapped as a point and as a building is one hospital


class HospitalFinder(Protocol):
    def find(self, location: Location, limit: int = 5) -> list[Hospital]: ...


def overpass_query(location: Location, radius_km: float) -> str:
    return (
        "[out:json][timeout:25];"
        f'nwr["amenity"="hospital"](around:{int(radius_km * 1000)},{location.lat},{location.lon});'
        "out center tags;"
    )


def parse_overpass(data: Mapping, location: Location) -> list[Hospital]:
    """Hospitals from an Overpass JSON answer, nearest first, duplicates removed."""
    if not isinstance(data, Mapping) or not isinstance(data.get("elements"), list):
        raise ToolError("map service answer was not in the expected format")
    found: list[tuple[Hospital, set[str]]] = []
    for element in data["elements"]:
        if not isinstance(element, Mapping):
            continue
        tags = element.get("tags") or {}
        centre = element.get("center") or element  # ways and relations carry a centre
        lat, lon = centre.get("lat"), centre.get("lon")
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            continue
        emergency = {"yes": True, "no": False}.get(str(tags.get("emergency", "")).lower())
        hospital = Hospital(
            name=str(tags.get("name:en") or tags.get("name") or "Unnamed hospital"),
            lat=float(lat),
            lon=float(lon),
            distance_km=round(haversine_km(location.lat, location.lon, lat, lon), 2),
            phone=tags.get("phone") or tags.get("contact:phone"),
            emergency=emergency,
        )
        found.append((hospital, {str(tags[key]) for key in ("name", "name:en") if tags.get(key)}))
    found.sort(key=lambda item: item[0].distance_km)
    unique: list[tuple[Hospital, set[str]]] = []
    for hospital, names in found:
        # the same hospital is often mapped twice (a point and a building): same name, same place
        if not any(
            names & kept_names and haversine_km(hospital.lat, hospital.lon, kept.lat, kept.lon) < DUPLICATE_KM
            for kept, kept_names in unique
        ):
            unique.append((hospital, names))
    return [hospital for hospital, _ in unique]


def _download(url: str, query: str, timeout: float) -> bytes:
    request = urllib.request.Request(
        url,
        data=urllib.parse.urlencode({"data": query}).encode(),
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


@dataclass
class OpenStreetMapFinder:
    """Real hospitals from OpenStreetMap through the public Overpass service.

    OpenStreetMap is edited by volunteers: a hospital can be missing, and its phone number or
    emergency tag can be missing or out of date. That is why a person confirms the choice.
    """

    radii_km: tuple[float, ...] = SEARCH_RADII_KM
    urls: tuple[str, ...] = OVERPASS_URLS
    timeout: float = 30.0  # for one request
    # For the whole search. Without it, every radius x every server could each wait the full
    # timeout (3 x 2 x 30 s = 3 minutes) while a person waits for the hospital list.
    budget_seconds: float = 45.0
    download: Callable[[str, str, float], bytes] = _download  # replaced in tests
    clock: Callable[[], float] = time.monotonic  # replaced in tests

    def find(self, location: Location, limit: int = 5) -> list[Hospital]:
        last_problem = "no answer"
        deadline = self.clock() + self.budget_seconds
        for radius in self.radii_km:
            query = overpass_query(location, radius)
            answer = None
            for url in self.urls:
                remaining = deadline - self.clock()
                if remaining <= 0:
                    raise ToolError(f"no hospital found with the map service in time ({last_problem})")
                try:
                    answer = json.loads(self.download(url, query, min(self.timeout, remaining)))
                    break
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
                    last_problem = type(error).__name__
            if answer is None:
                continue  # both servers failed for this radius
            hospitals = parse_overpass(answer, location)
            if hospitals:
                return hospitals[:limit]
        raise ToolError(f"no hospital found with the map service ({last_problem})")


@dataclass
class SampleHospitalFinder:
    """FAKE hospitals placed near the given location. For offline tests and demos only."""

    def find(self, location: Location, limit: int = 5) -> list[Hospital]:
        offsets = [(0.010, 0.004, "SAMPLE Hospital A (fake)"), (0.025, -0.010, "SAMPLE Hospital B (fake)"),
                   (0.060, 0.020, "SAMPLE Hospital C (fake)")]
        hospitals = [
            Hospital(
                name=name,
                lat=location.lat + dlat,
                lon=location.lon + dlon,
                distance_km=round(haversine_km(location.lat, location.lon, location.lat + dlat, location.lon + dlon), 2),
                phone=None,
                emergency=True,
                source="sample",
            )
            for dlat, dlon, name in offsets
        ]
        return hospitals[:limit]


# ---- SMS --------------------------------------------------------------------------------------


class SmsSender(Protocol):
    def send(self, contact: Contact, text: str) -> str: ...


@dataclass
class DryRunSmsSender:
    """Sends nothing. Keeps what would have been sent."""

    sent: list[tuple[Contact, str]] = field(default_factory=list)

    def send(self, contact: Contact, text: str) -> str:
        self.sent.append((contact, text))
        return "dry-run"


class TwilioSmsSender:
    """Sends a real SMS with Twilio. Needs TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN and
    TWILIO_FROM_NUMBER in .env. A trial account can only text numbers verified in the console."""

    def __init__(self, env: Mapping[str, str] = os.environ) -> None:
        missing = [
            key for key in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER")
            if not env.get(key)
        ]
        if missing:
            raise ToolError("missing in .env: " + ", ".join(missing))
        from twilio.rest import Client  # imported here so the other tools work without Twilio

        self._client = Client(env["TWILIO_ACCOUNT_SID"], env["TWILIO_AUTH_TOKEN"])
        self._from = env["TWILIO_FROM_NUMBER"]

    def send(self, contact: Contact, text: str) -> str:
        try:
            message = self._client.messages.create(to=contact.phone, from_=self._from, body=text)
        except Exception as error:  # the Twilio error text can contain the number, so keep only its kind
            code = getattr(error, "code", None)
            raise ToolError(
                f"SMS to {mask_phone(contact.phone)} failed ({type(error).__name__}"
                f"{', code ' + str(code) if code else ''})"
            ) from None
        return str(message.sid)


# ---- calling a hospital -----------------------------------------------------------------------


class HospitalCaller(Protocol):
    def call(self, hospital: Hospital, script: str, token: ApprovalToken) -> str: ...


@dataclass
class DryRunCaller:
    """Places no call. Keeps what would have been said. Still checks the approval token."""

    calls: list[tuple[Hospital, str]] = field(default_factory=list)

    def call(self, hospital: Hospital, script: str, token: ApprovalToken) -> str:
        require_token(token, hospital)
        self.calls.append((hospital, script))
        return "dry-run"


# ---- message texts ----------------------------------------------------------------------------


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def build_sms(wearer: str, alert_text: str, time_text: str, location: Location | None, test: bool) -> str:
    prefix = "TEST (prototype, not a real emergency): " if test else ""
    place = (
        f"Approximate location ({location.source}): {location.map_link()}"
        if location is not None
        else "Location: not available (the wearer's location is turned off)."
    )
    return (
        f"{prefix}{_capital(wearer)}'s smartwatch detected: {alert_text} at {time_text}. "
        f"They did not respond. {place}"
    )


def build_call_script(wearer: str, alert_text: str, location: Location, hospital: Hospital, test: bool) -> str:
    prefix = "This is a test message from a student prototype, not a real emergency. " if test else ""
    return (
        f"{prefix}This is an automatic message from a smartwatch. {_capital(wearer)} may need medical help. "
        f"Detected: {alert_text}. The wearer did not respond. "
        f"Approximate position: latitude {location.lat:.4f}, longitude {location.lon:.4f}. "
        f"Nearest hospital chosen: {hospital.name}."
    )
