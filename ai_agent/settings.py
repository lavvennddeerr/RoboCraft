"""Settings, read from the environment (a .env file is loaded if present).
Nothing secret or personal is stored in the code. Copy .env.example to .env and fill it in on
your own computer. The .env file must never be committed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping

from ai_agent.models import Contact, Location, PatientProfile

# Central Irbid. A SIMULATED position, because the simulator has no GPS. Change it in .env.
DEFAULT_LAT, DEFAULT_LON = 32.5556, 35.8469


@dataclass(frozen=True)
class Settings:
    wearer_name: str = "the wearer"
    contacts: tuple[Contact, ...] = ()
    location: Location = field(default_factory=lambda: Location(DEFAULT_LAT, DEFAULT_LON, "simulated"))
    countdown_seconds: float = 30.0  # time the wearer has to answer before anything is sent
    approval_seconds: float = 60.0  # time a person has to approve the hospital call
    patient_profile: PatientProfile = field(default_factory=PatientProfile)
    # A pulse a little above the resting limit is watched silently this long before the wearer
    # is asked (0: off, the old 30 s check). Forced cases are always asked at 30 s.
    mild_watch_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not 5 <= self.countdown_seconds <= 300:
            raise ValueError("countdown_seconds must be between 5 and 300")
        if not 5 <= self.approval_seconds <= 600:
            raise ValueError("approval_seconds must be between 5 and 600")
        if not 0 <= self.mild_watch_seconds <= 600:
            raise ValueError("mild_watch_seconds must be between 0 and 600")


def parse_contacts(text: str) -> tuple[Contact, ...]:
    """'Mother:+962790000000,Friend:+962780000000' -> contacts."""
    contacts = []
    entries = [part.strip() for part in text.split(",") if part.strip()]
    for number, item in enumerate(entries, start=1):
        name, separator, phone = item.rpartition(":")
        if not separator:
            # do not repeat the entry: it may hold a phone number
            raise ValueError(f"contact entry {number} must look like Name:+962790000000")
        contacts.append(Contact(name.strip(), phone.strip()))
    return tuple(contacts)


def _profile_from_env(env: Mapping[str, str], defaults: PatientProfile) -> PatientProfile:
    raw_min = env.get("PATIENT_REST_MIN_BPM", "").strip()
    raw_max = env.get("PATIENT_REST_MAX_BPM", "").strip()
    raw_persist = env.get("PATIENT_PERSIST_SECONDS", "").strip()
    raw_label = env.get("PATIENT_PROFILE_LABEL", "").strip()

    rest_min = _number(env, "PATIENT_REST_MIN_BPM", defaults.rest_min_bpm)
    rest_max = _number(env, "PATIENT_REST_MAX_BPM", defaults.rest_max_bpm)
    persist = (
        _number(env, "PATIENT_PERSIST_SECONDS", 0.0) if raw_persist else defaults.persist_seconds
    )
    label = raw_label or (
        "customized"
        if (raw_min or raw_max or raw_persist)
        else defaults.label
    )
    return PatientProfile(
        label=label,
        rest_min_bpm=rest_min,
        rest_max_bpm=rest_max,
        persist_seconds=persist,
    )


def _number(env: Mapping[str, str], key: str, default: float) -> float:
    """A number from the environment. A missing or blank value (KEY=) means the default."""
    raw = (env.get(key) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{key} must be a number") from None


def settings_from_env(env: Mapping[str, str]) -> Settings:
    defaults = Settings()
    return Settings(
        wearer_name=env.get("WEARER_NAME", "").strip() or defaults.wearer_name,
        contacts=parse_contacts(env.get("CONTACTS", "")),
        location=Location(
            _number(env, "LOCATION_LAT", DEFAULT_LAT),
            _number(env, "LOCATION_LON", DEFAULT_LON),
            "simulated",
        ),
        countdown_seconds=_number(env, "COUNTDOWN_SECONDS", defaults.countdown_seconds),
        approval_seconds=_number(env, "APPROVAL_SECONDS", defaults.approval_seconds),
        patient_profile=_profile_from_env(env, defaults.patient_profile),
        mild_watch_seconds=_number(env, "MILD_WATCH_SECONDS", defaults.mild_watch_seconds),
    )


def load_settings() -> Settings:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # python-dotenv is in requirements.txt; fall back to real environment
        pass
    return settings_from_env(os.environ)