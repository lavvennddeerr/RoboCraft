"""Small data types shared by the agent and its tools."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime

PHONE_PATTERN = re.compile(r"^\+\d{8,15}$")


class ToolError(Exception):
    """A tool (map lookup, SMS, call) failed. The message is safe to show and to log."""


def mask_phone(phone: str) -> str:
    """Keep only the last 3 digits, so logs and screens never hold a full number."""
    return "*" * max(len(phone) - 3, 0) + phone[-3:]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line distance over the earth's surface, in km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 6371.0088 * 2 * math.asin(math.sqrt(a))


@dataclass(frozen=True)
class PatientProfile:
    """Customized resting heart-rate baseline for a specific wearer/patient.

    This supports individual baseline variation (for example, people with heart
    conditions) without making a medical diagnosis.
    """

    label: str = "default"
    rest_min_bpm: float = 40.0
    rest_max_bpm: float = 120.0
    persist_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("patient profile label must not be empty")
        if not (math.isfinite(self.rest_min_bpm) and math.isfinite(self.rest_max_bpm)):
            raise ValueError("rest_min_bpm and rest_max_bpm must be finite numbers")
        if self.rest_min_bpm <= 0 or self.rest_max_bpm <= 0:
            raise ValueError("rest_min_bpm and rest_max_bpm must be positive")
        if not self.rest_min_bpm < self.rest_max_bpm:
            raise ValueError("rest_min_bpm must be below rest_max_bpm")
        if self.persist_seconds is not None:
            if not math.isfinite(self.persist_seconds) or self.persist_seconds < 0:
                raise ValueError("persist_seconds must be non-negative when set")


@dataclass(frozen=True)
class Location:
    lat: float
    lon: float
    source: str  # "simulated", "browser_gps", "watch" or "manual"

    def __post_init__(self) -> None:
        if (
            isinstance(self.lat, bool)
            or isinstance(self.lon, bool)
            or not math.isfinite(self.lat)
            or not math.isfinite(self.lon)
            or not (-90 <= self.lat <= 90 and -180 <= self.lon <= 180)
        ):
            raise ValueError("latitude must be -90..90 and longitude -180..180")
        if self.source not in ("simulated", "browser_gps", "watch", "manual"):
            raise ValueError("location source is not supported")

    def map_link(self) -> str:
        return (
            f"https://www.openstreetmap.org/?mlat={self.lat:.5f}&mlon={self.lon:.5f}"
            f"#map=17/{self.lat:.5f}/{self.lon:.5f}"
        )


@dataclass(frozen=True)
class Contact:
    name: str
    phone: str  # international format, for example +962790000000

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("contact name must not be empty")
        if not PHONE_PATTERN.match(self.phone):
            raise ValueError("phone must look like +962790000000 (plus sign, 8-15 digits)")


@dataclass(frozen=True)
class Hospital:
    name: str
    lat: float
    lon: float
    distance_km: float
    phone: str | None = None  # often missing in map data
    emergency: bool | None = None  # map tag emergency=yes/no, None when nobody entered it
    source: str = "openstreetmap"


@dataclass(frozen=True)
class AlertInfo:
    """Why the detector raised the alert. Built from the detector's decision."""

    time: datetime
    hr_bpm: float
    seconds_abnormal: float
    reason: str = "persistent_abnormal_hr"
    safe_range: tuple[float, float] | None = None
    baseline_kind: str = "normal"
    trend_bpm: tuple[float, ...] = ()
    activity: str = "rest"  # "rest", "exercise" or "recovery": which limits were broken
    # With a selected person: the pulse their learned model expected (reason "unexplained_gap":
    # inside the limits, but far above it).
    expected_bpm: float | None = None

    def describe(self) -> str:
        doing = {
            "exercise": "during exercise",
            "recovery": "just after exercise",
        }.get(self.activity, "at rest")
        if self.reason == "unexplained_gap" and self.expected_bpm is not None:
            return (
                f"heart rate about {self.hr_bpm:.0f} BPM {doing}, inside the limits but about "
                f"{self.hr_bpm - self.expected_bpm:.0f} BPM above the {self.expected_bpm:.0f} BPM "
                f"expected for this person's movement, for {self.seconds_abnormal:.0f} s"
            )
        if self.safe_range is not None:
            low_bpm, high_bpm = self.safe_range
            kind = "patient safe range" if self.activity == "rest" else "safe range for exercise"
            range_text = f"{kind} ({low_bpm:.0f}-{high_bpm:.0f} BPM)"
        else:
            range_text = "the safe range"
        return (
            f"heart rate about {self.hr_bpm:.0f} BPM {doing}, "
            f"outside {range_text} for {self.seconds_abnormal:.0f} s"
        )