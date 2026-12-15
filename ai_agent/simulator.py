"""Local HTTP bridge between the smartwatch simulator and the emergency agent.

Run with ``python -m ai_agent.simulator`` and open http://127.0.0.1:8765.
The browser sends generated sensor windows; this bridge is for demonstrations, not a wearable.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from dataclasses import replace
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ai_agent.agent import CaseResult, EmergencyAgent, LOG_PATH, Outcome, write_case
from ai_agent.calibration import AutoBaselineLearner
from ai_agent.detector import Decision, DetectorConfig, EmergencyDetector
from ai_agent.history import HISTORY_PATH, EventLog
from ai_agent.interaction import ApprovalResult, Interaction, UserResponse
from ai_agent.llm import TriageAssistant
from ai_agent.live_tools import (
    ContactAlertSender,
    FallbackFinder,
    NominatimFinder,
    NtfyNotifier,
    TwilioTestCaller,
    LIVE_LOCATION_SOURCES,
    TwilioVoiceAlert,
    location_line,
)
from ai_agent.models import (
    PHONE_PATTERN,
    AlertInfo,
    Contact,
    Hospital,
    Location,
    ToolError,
    haversine_km,
)
from ai_agent.ntfy_approval import POLL_SECONDS, NtfyApprovalRequest
from ai_agent.context import BackgroundJudge
from ai_agent.personal import PersonalPulse
from ai_agent.planner import GOAL, make_planner
from ai_agent.settings import Settings, load_settings
from ai_agent.tools import (
    DryRunCaller,
    DryRunSmsSender,
    OpenStreetMapFinder,
    TwilioSmsSender,
)
from data_processing.features import features_from_window
from data_processing.hr_estimator import HeartRateEstimator, window_heart_rate
from data_processing.signal_quality import assess, inputs_from_features
from shared.sensor_window import SensorWindow

SIMULATOR_DIR = Path(__file__).resolve().parents[1] / "smartwatch_simulator"
MAX_BODY_BYTES = 1_000_000
# Calibration learns only 40-120 BPM and the jury's simulated readings wander a few BPM around the
# baseline, so the baseline must stay clear of both ends.
JURY_BASELINE_MIN, JURY_BASELINE_MAX = 48, 112
LOCAL_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}
PHONE_APPROVAL_SECONDS = 120.0  # default time for a contact to answer on their phone
TWILIO_KEYS = ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER")


# The wearer's choice about sharing the location (true/false only, never the position). Local
# file, ignored by git.
CONSENT_PATH = Path(__file__).resolve().parents[1] / "logs" / "location_consent.json"


def read_consent(path: Path | None) -> bool:
    """The saved choice; anything missing or unreadable means "no"."""
    if path is None:
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("share_location") is True
    except (OSError, ValueError, AttributeError):
        return False


def save_consent(path: Path | None, share: bool) -> None:
    """Keep only the choice. A failure is printed and ignored: it never stops the watch."""
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"share_location": share}), encoding="utf-8")
    except OSError as error:
        print(f"[location consent] could not save the choice ({type(error).__name__})", flush=True)


# A typed pulse is sent as a direct reading only below what the signal reading handles
# (README, "What the watch reads"): the page sends it under 50 BPM still and under 100 BPM
# while walking or exercising. 100 BPM and up always goes through the signal reading.
DIRECT_LOWEST_BPM = 30.0
DIRECT_BELOW_BPM = 100.0


def check_direct_bpm(value: Any) -> float:
    """The direct reading as a number, or ValueError if it is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("direct_bpm must be a number")
    bpm = float(value)
    if not DIRECT_LOWEST_BPM <= bpm < DIRECT_BELOW_BPM:
        raise ValueError(
            f"direct_bpm must be from {DIRECT_LOWEST_BPM:.0f} to below {DIRECT_BELOW_BPM:.0f} BPM; "
            "higher pulses go through the signal reading"
        )
    return bpm


def build_contact_channels(
    settings: Settings,
    env: Any,
    sms_factory: Any = TwilioSmsSender,
    ntfy_factory: Any = NtfyNotifier,
    voice_factory: Any = TwilioVoiceAlert,
) -> tuple[Settings, Any, NtfyApprovalRequest | None, list[str]]:
    """How the emergency contacts are told, and where they approve the hospital call.

    - Contacts: CONTACTS, or else TEST_PHONE_NUMBER as the one emergency contact.
    - SMS through the Twilio account in .env (a trial account works for verified numbers).
      With TWILIO_VOICE_ALERTS=true (paid account), also a voice call at the same time.
    - ntfy.sh (free, no account) as the backup channel and for the approval buttons. It is on
      when SMS is configured, when NTFY_TOPIC is set, or with SIMULATOR_ENABLE_NTFY=true.
    - Nothing configured: dry run, and the approval is given in the browser page.
    Returns (settings, sender, phone approval or None, notes for the operator).
    """
    notes: list[str] = []
    contacts = settings.contacts
    if not contacts:
        number = (env.get("TEST_PHONE_NUMBER") or "").strip()
        if number:
            try:
                contacts = (Contact("Emergency contact", number),)
            except ValueError:
                notes.append("TEST_PHONE_NUMBER must look like +962790000000; SMS disabled")

    sms = voice = None
    if contacts and all((env.get(key) or "").strip() for key in TWILIO_KEYS):
        try:
            sms = sms_factory(env)
        except (ToolError, ImportError) as error:
            notes.append(f"SMS unavailable ({type(error).__name__})")
        if (env.get("TWILIO_VOICE_ALERTS") or "").strip().lower() == "true":
            try:
                voice = voice_factory(env)
            except (ToolError, ImportError) as error:
                notes.append(f"voice call unavailable ({type(error).__name__})")

    ntfy_wanted = (
        (env.get("SIMULATOR_ENABLE_NTFY") or "").strip().lower() == "true"
        or bool((env.get("NTFY_TOPIC") or "").strip())
        or sms is not None
        or voice is not None
    )
    ntfy = ntfy_factory((env.get("NTFY_TOPIC") or "").strip() or None) if ntfy_wanted else None
    if sms is None and voice is None and ntfy is None:
        return settings, DryRunSmsSender(), None, notes

    approval = NtfyApprovalRequest(ntfy.topic) if ntfy is not None else None
    footer = f"\n\nApprove or refuse the hospital call: {ntfy.url}" if ntfy is not None else ""
    if not contacts:
        contacts = (Contact("Topic subscribers", "+962790000000"),)  # ntfy only; never texted
    approval_seconds = settings.approval_seconds
    if approval is not None and not (env.get("APPROVAL_SECONDS") or "").strip():
        approval_seconds = max(approval_seconds, PHONE_APPROVAL_SECONDS)
    settings = replace(settings, contacts=contacts, approval_seconds=approval_seconds)
    return settings, ContactAlertSender(sms, ntfy, footer, voice=voice), approval, notes


def build_hospital_caller(env: Any, factory: Any = TwilioTestCaller) -> tuple[Any, list[str]]:
    """The approved "hospital call": a REAL call to the team's test phone (HOSPITAL_TEST_NUMBER),
    which plays the hospital, or a dry run. A real hospital is never dialled by this prototype."""
    number = (env.get("HOSPITAL_TEST_NUMBER") or "").strip()
    if not number:
        return DryRunCaller(), []
    if not PHONE_PATTERN.match(number):
        return DryRunCaller(), ["HOSPITAL_TEST_NUMBER must look like +962790000000; call is a dry run"]
    try:
        return factory(env), []
    except (ToolError, ImportError) as error:
        return DryRunCaller(), [f"hospital test call unavailable ({type(error).__name__}); dry run"]
# Moments when the wearer is deliberately NOT asked: logged only (console, page, monitoring.jsonl).
QUIET_NOTES = {
    "moving": "exercise, pulse within the exercise limits: not asked",
    "recovering": "recovery after exercise, pulse coming down within limits: not asked",
    "watching_silently": "a little above the resting limit: watching silently, not asked yet",
    "watching_gap": "inside the limits but far above this person's expected pulse: watching silently, not asked yet",
}
QUIET_BACK_IN_RANGE = "back in range during the silent watch: wearer never asked"
QUIET_BACK_TO_EXPECTED = "back near this person's expected pulse: wearer never asked"

DISMISS_REASONS = {
    "fine": "I am fine",
    "exercise": "I was exercising",
    "false_reading": "The reading was wrong",
    "other": "Other",
}


class PrefetchFinder:
    """Looks for hospitals while the wearer countdown runs, so the list is ready when approval starts."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._cache: tuple[Location, list[Hospital] | None] | None = None
        self._lock = threading.Lock()

    def prefetch(self, location: Location) -> None:
        def work() -> None:
            try:
                found = self.inner.find(location, limit=5)
            except Exception:
                found = None
            with self._lock:
                self._cache = (location, found)

        threading.Thread(target=work, daemon=True, name="hospital-prefetch").start()

    def find(self, location: Location, limit: int = 5) -> list[Hospital]:
        with self._lock:
            cached = self._cache
        if (
            cached
            and cached[1]
            and haversine_km(location.lat, location.lon, cached[0].lat, cached[0].lon) < 1.0
        ):
            return cached[1][:limit]
        return self.inner.find(location, limit)


class SimulatorInteraction(Interaction):
    """Wait for wearer and approver choices made in the browser."""

    def __init__(self, runtime: SimulatorRuntime) -> None:
        self.runtime = runtime

    def ask_wearer(self, text: str, seconds: float) -> UserResponse | None:
        runtime = self.runtime
        with runtime._condition:
            runtime._phase = "wearer_check"
            runtime._prompt = text
            runtime._wearer_started = time.monotonic()
            runtime._deadline = runtime._wearer_started + seconds
            runtime._pending = "wearer"
            runtime._wearer_response = None
            runtime._condition.notify_all()
            runtime.history.add("wearer_question", f"asked, {seconds:.0f} s to answer")
            while runtime._pending == "wearer":
                remaining = runtime._deadline - time.monotonic()
                if remaining <= 0:
                    runtime._pending = None
                    break
                runtime._condition.wait(remaining)
            response = runtime._wearer_response
            runtime._deadline = None
            runtime._prompt = ""
            if runtime._phase == "wearer_check":
                runtime._phase = "processing"
            runtime.history.add("wearer_answer", answer_summary(response))
            return response

    def ask_approval(
        self, text: str, hospitals: list[Hospital], seconds: float
    ) -> ApprovalResult | None:
        runtime = self.runtime
        with runtime._condition:
            runtime._phase = "approval"
            runtime._prompt = text
            runtime._hospitals = list(hospitals)
            runtime._deadline = time.monotonic() + seconds
            runtime._pending = "approval"
            runtime._approval_response = None
            runtime._approval_round += 1
            runtime._approval_warning = None
            runtime._approval_channel = "phone" if runtime.phone_approval is not None else "browser"
            if runtime.phone_approval is not None:
                threading.Thread(
                    target=runtime._watch_phone_approval,
                    args=(runtime._approval_round, text, list(hospitals)),
                    name="phone-approval",
                    daemon=True,
                ).start()
            runtime._condition.notify_all()
            while runtime._pending == "approval":
                remaining = runtime._deadline - time.monotonic()
                if remaining <= 0:
                    runtime._pending = None
                    break
                runtime._condition.wait(remaining)
            response = runtime._approval_response
            runtime._deadline = None
            runtime._prompt = ""
            runtime._hospitals = []
            if runtime._phase == "approval":
                runtime._phase = "processing"
            runtime.history.add("approval", approval_summary(response, runtime._approval_channel))
            return response


def answer_summary(response: UserResponse | None) -> str:
    """For the event log: the kind of answer and, for a button, its fixed reason. Never the
    wearer's own typed words."""
    if response is None:
        return "no answer in time"
    if response.kind == "need_help":
        return "asked for help"
    fixed = response.reason if response.reason in DISMISS_REASONS.values() else "a reply"
    return f"dismissed: {fixed}"


def approval_summary(response: ApprovalResult | None, channel: str) -> str:
    """For the event log: approved, refused or no answer, and where. No hospital or person."""
    where = "on the phone" if channel == "phone" else "in the browser"
    if response is None:
        return f"no answer in time ({where})"
    return f"{'approved' if response.approved else 'refused'} {where}"


class SimulatorRuntime:
    """Owns the estimator, detector and emergency workflow for one local simulator session."""

    def __init__(
        self,
        settings: Settings,
        estimator: Any,
        finder: Any,
        sms: Any,
        caller: Any,
        detector: EmergencyDetector | None = None,
        log_path: Path = LOG_PATH,
        assistant: TriageAssistant | None = None,
        phone_approval: NtfyApprovalRequest | None = None,
        channel_notes: list[str] | None = None,
        personal: PersonalPulse | None = None,
        consent_path: Path | None = None,
        history: EventLog | None = None,
    ) -> None:
        self.settings = settings
        # "سجل الأحداث" on the page: display only; off (None) unless given. A failing database
        # never stops the watch (EventLog catches its own errors).
        self.history = history if history is not None else EventLog(None)
        # When set, the emergency contact approves the hospital call on their phone, not the wearer.
        self.phone_approval = phone_approval
        self.channel_notes = list(channel_notes or [])
        self.estimator = estimator
        self.finder = finder
        self.sms = sms
        self.caller = caller
        # The normal-mode limits come from settings (PATIENT_REST_* in .env) unless a detector
        # with its own profile was given.
        self._base_profile = (
            detector.profile if detector is not None and detector.profile is not None
            else settings.patient_profile
        )
        self.detector = detector or EmergencyDetector(
            DetectorConfig(mild_watch_seconds=settings.mild_watch_seconds)
        )
        self.detector.profile = self._base_profile
        # The "Person" selector: Default (None) or one PPG-DaLiA subject's learned expected pulse.
        self.personal = personal if personal is not None else PersonalPulse()
        self.detector.set_personal(self.personal.limits())
        self.log_path = log_path
        self.assistant = assistant or TriageAssistant()
        # With the local model, it reads the situation's facts before the wearer is checked. A
        # little over at rest: it may ask earlier only when code confirms the pulse is getting
        # worse. Exercise or recovery: it may say "watch quietly" (30 s more at most). Code rules
        # come first. CONTEXT_JUDGE=off: never.
        if (
            self.detector.judge is None
            and self.assistant.enabled
            and os.environ.get("CONTEXT_JUDGE", "").strip().lower() != "off"
        ):
            self.detector.judge = BackgroundJudge(self.assistant)

        self._condition = threading.Condition(threading.RLock())
        self._mode = "normal"
        self._phase = "normal"
        self._pending: str | None = None
        self._deadline: float | None = None
        self._wearer_started = 0.0
        self._prompt = ""
        self._hospitals: list[Hospital] = []
        self._wearer_response: UserResponse | None = None
        self._approval_response: ApprovalResult | None = None
        self._approval_round = 0
        self._approval_channel = "phone" if phone_approval is not None else "browser"
        self._approved_on_phone = False  # this case was approved with a button on the phone
        self._approval_warning: str | None = None
        # What the agent is doing in the current case: goal, plan, decisions (no personal data).
        self._agent_trace: dict[str, Any] | None = None
        self._learner: AutoBaselineLearner | None = None
        self._calibration_skipped = 0
        self._profile = None
        # Only the browser's live position is used. There is no fixed fallback position: without
        # it, the agent cannot search for hospitals and says so.
        self._current_location: Location | None = None
        # The wearer's consent to put a map link in the contact's ntfy alert. Set only by the page
        # (the setup step or the checkbox). With consent_path, the CHOICE (true/false) is kept in
        # that local file so it survives a restart; the position itself is never saved.
        self.consent_path = consent_path
        self._share_location = read_consent(consent_path)
        if isinstance(sms, ContactAlertSender):
            sms.shared_location = self._shared_location_line
        self._alert_info: AlertInfo | None = None
        self._hr_history: list[float] = []
        self._response_source: str | None = None
        self._response_warning: str | None = None
        self._last_decision: Decision | None = None
        self._last_hr: float | None = None
        self._last_direct = False
        self._last_movement: float | None = None
        self._last_quality: str = "waiting"
        self._last_window_time: str | None = None
        self._quiet_log: list[dict[str, Any]] = []  # last 20 "not asked" notes (no personal data)
        self._quiet_last: str | None = None
        self._case_result: CaseResult | None = None
        self._call_script: str | None = None
        self._case_error: str | None = None
        self._audit_error: str | None = None
        self._agent_thread: threading.Thread | None = None
        self.interaction = SimulatorInteraction(self)

    @classmethod
    def create_default(cls) -> SimulatorRuntime:
        settings = load_settings()
        settings, sms, phone_approval, notes = build_contact_channels(settings, os.environ)
        caller, caller_notes = build_hospital_caller(os.environ)
        notes += caller_notes

        finder = PrefetchFinder(
            FallbackFinder(
                (
                    OpenStreetMapFinder(timeout=8.0, radii_km=(5.0, 15.0)),
                    NominatimFinder(),
                )
            )
        )
        return cls(
            settings,
            HeartRateEstimator(),
            finder,
            sms,
            caller,
            assistant=TriageAssistant.from_env(),
            phone_approval=phone_approval,
            channel_notes=notes,
            consent_path=CONSENT_PATH,
            history=EventLog(HISTORY_PATH),
        )

    def select_person(self, person: str | None) -> dict[str, Any]:
        """Default or one of S1..S15. The fixed limits and forced checks stay the same for all."""
        with self._condition:
            if self._worker_running():
                raise RuntimeError("cannot change the person while an emergency workflow is active")
            self.personal.select(person)
            self.detector.set_personal(self.personal.limits())
            return self.snapshot()

    def select_mode(self, mode: str) -> dict[str, Any]:
        if mode not in ("normal", "patient"):
            raise ValueError("mode must be 'normal' or 'patient'")
        with self._condition:
            if self._worker_running():
                raise RuntimeError("cannot change mode while an emergency workflow is active")
            self.detector.reset()
            self.detector.profile = self._base_profile
            self._mode = mode
            self._profile = None
            self._learner = AutoBaselineLearner() if mode == "patient" else None
            self._calibration_skipped = 0
            self._phase = "calibrating" if mode == "patient" else "normal"
            self._last_decision = None
            self._case_result = None
            self._call_script = None
            self._case_error = None
            self._audit_error = None
            self._alert_info = None
            self._agent_trace = None
            self._hr_history = []
            self._response_source = None
            self._response_warning = None
            return self.snapshot()

    def reset(self) -> dict[str, Any]:
        with self._condition:
            if self._worker_running():
                raise RuntimeError("cannot reset while an emergency workflow is active")
            self.detector.reset()
            self.detector.profile = self._base_profile
            self._mode = "normal"
            self._phase = "normal"
            self._learner = None
            self._calibration_skipped = 0
            self._profile = None
            self._pending = None
            self._deadline = None
            self._prompt = ""
            self._hospitals = []
            self._last_decision = None
            self._last_hr = None
            self._last_direct = False
            self._last_movement = None
            self._last_quality = "waiting"
            self._last_window_time = None
            self._quiet_log, self._quiet_last = [], None
            self.personal.reset()  # the movement history; the selected person stays
            self._case_result = None
            self._call_script = None
            self._case_error = None
            self._audit_error = None
            self._alert_info = None
            self._agent_trace = None
            self._hr_history = []
            self._response_source = None
            self._response_warning = None
            return self.snapshot()

    def clear_case(self) -> dict[str, Any]:
        """Close a finished case and keep monitoring with the same mode and calibrated profile.

        A dismissed alert starts the detector's cool-down (so someone who just exercised is not
        asked again at once); any other ending simply re-arms the detector.
        """
        with self._condition:
            if self._worker_running():
                raise RuntimeError("cannot close the case while an emergency workflow is active")
            result = self._case_result
            if result is not None and result.outcome == Outcome.DISMISSED:
                self.detector.dismiss()
            else:
                profile = self.detector.profile
                self.detector.reset(keep_history=True)  # the episode count spans cases
                self.detector.profile = profile
            self._phase = (
                "calibrating" if self._mode == "patient" and self._profile is None else "normal"
            )
            self._pending = None
            self._deadline = None
            self._prompt = ""
            self._hospitals = []
            self._last_decision = None
            self._case_result = None
            self._call_script = None
            self._case_error = None
            self._audit_error = None
            self._alert_info = None
            self._agent_trace = None
            self._hr_history = []
            self._response_source = None
            self._response_warning = None
            return self.snapshot()

    def process_window(
        self,
        window: SensorWindow,
        location: Location | None = None,
        direct_bpm: float | None = None,
    ) -> dict[str, Any]:
        """direct_bpm: a pulse typed in "جرّب حالتك" below what the signal reading handles. It is
        used as the watch's own number (not read from the PPG wave, not from the model); the
        movement and the signal check still come from the window, and the same detector, agent
        and approval steps run on it."""
        if window.source != "synthetic":
            raise ValueError("the browser simulator accepts synthetic windows only")
        if location is not None and location.source not in (
            "browser_gps",
            "simulated",
            "watch",
            "manual",
        ):
            raise ValueError("location source is not supported")
        values = features_from_window(window)
        movement, concentration = inputs_from_features(values)
        quality = assess(movement, concentration, self.detector.config.limits)
        if direct_bpm is None:
            hr_bpm = window_heart_rate(self.estimator, window, values)
        else:
            hr_bpm = check_direct_bpm(direct_bpm)
        timestamp = datetime.fromisoformat(window.timestamp)
        self.history.add(
            "reading",
            f"signal {quality.reason}" + (", direct reading" if direct_bpm is not None else ""),
            hr_bpm,
            timestamp,
        )

        start_agent = False
        with self._condition:
            if self._case_result is not None or self._case_error is not None:
                return self.snapshot()
            if location is not None and location.source in LIVE_LOCATION_SOURCES:
                self._current_location = location
            self._last_hr = hr_bpm
            self._last_direct = direct_bpm is not None
            self._last_movement = movement
            self._last_quality = quality.reason
            self._last_window_time = window.timestamp
            self._hr_history.append(hr_bpm)
            self._hr_history = self._hr_history[-20:]
            if self._worker_running():
                self._condition.notify_all()
                return self.snapshot()

            from ai_agent.detector import Reading

            # The movement history is kept for whoever is selected; with Default no expected
            # pulse is computed and the detector gets None (exactly as without this feature).
            expected = self.personal.update(movement)
            # The detector runs during calibration too (with the default limits), so a wearer
            # in trouble while the watch is still learning is not missed.
            decision = self.detector.update(
                Reading(timestamp, hr_bpm, movement, concentration, expected)
            )
            self._last_decision = decision
            self._note_quiet(decision, timestamp)
            calibrating = self._mode == "patient" and self._profile is None
            # a typed direct reading is never learned as the wearer's own resting range
            if calibrating and quality.reliable and decision.activity == "rest" and direct_bpm is None:
                if self._learner is None:
                    raise RuntimeError("patient calibration is unavailable")
                learner = self._learner
                # Learn only from windows the default limits call normal at rest (not during or
                # just after exercise), and never a rate outside 40-120 BPM.
                if (
                    decision.reason == "within_range"
                    and learner.floor_min_bpm <= hr_bpm <= learner.ceiling_max_bpm
                ):
                    calibrated = learner.feed(hr_bpm)
                    if calibrated["converged"]:
                        self._profile = calibrated["profile"]
                        self.detector.profile = self._profile
                        calibrating = False
                else:
                    self._calibration_skipped += 1
            self._phase = (
                "calibrating"
                if calibrating and decision.status in ("normal", "remeasure")
                else decision.status
            )
            start_agent = decision.status == "alert"
            if start_agent:
                self._phase = "processing"
            self._condition.notify_all()

        if start_agent:
            self.history.add(
                "alert", f"{decision.reason} ({decision.activity})", hr_bpm, timestamp
            )
            with self._condition:
                alert = AlertInfo(
                    time=timestamp,
                    hr_bpm=hr_bpm,
                    seconds_abnormal=decision.seconds_abnormal,
                    safe_range=self.detector.range_for(decision.activity),
                    baseline_kind=(
                        "calibrated"
                        if self._profile is not None and decision.activity == "rest"
                        else "normal"
                    ),
                    trend_bpm=tuple(self._hr_history),
                    activity=decision.activity,
                    reason=decision.reason,
                    expected_bpm=(
                        self.personal.expected_bpm if decision.reason == "unexplained_gap" else None
                    ),
                )
                self._alert_info = alert
            thread = threading.Thread(
                target=self._run_agent,
                args=(alert,),
                name="simulator-emergency-agent",
                daemon=True,
            )
            with self._condition:
                self._agent_thread = thread
            thread.start()
        return self.snapshot()

    def respond_wearer(
        self, kind: str, reason: str = "", text: str = ""
    ) -> dict[str, Any]:
        interpretation = None
        if kind == "text":
            if not isinstance(text, str):
                raise ValueError("custom response must be text")
            cleaned = " ".join(text.split())
            if not cleaned or len(cleaned) > 500:
                raise ValueError("custom response must contain 1 to 500 characters")
            with self._condition:
                if self._pending != "wearer" or self._alert_info is None:
                    raise ValueError("there is no active wearer countdown")
                alert = self._alert_info
            interpretation = self.assistant.interpret_response(cleaned, alert)

        with self._condition:
            if self._pending != "wearer":
                raise ValueError("there is no active wearer countdown")
            if kind == "text":
                if interpretation is None:
                    raise RuntimeError("custom response interpretation is unavailable")
                self._response_source = interpretation.source
                self._response_warning = interpretation.warning
                if interpretation.intent == "dismiss":
                    self._wearer_response = UserResponse("dismiss", interpretation.reason)
                else:
                    self._wearer_response = UserResponse("need_help")
            elif kind == "dismiss":
                if reason not in DISMISS_REASONS:
                    raise ValueError("choose a valid reason to dismiss")
                self._wearer_response = UserResponse("dismiss", DISMISS_REASONS[reason])
            elif kind == "need_help":
                self._wearer_response = UserResponse("need_help")
            else:
                raise ValueError("kind must be 'dismiss' or 'need_help'")
            self._pending = None
            self._condition.notify_all()
            return self.snapshot()

    def extend_wearer(
        self, seconds: float = 20.0, max_total: float = 90.0
    ) -> dict[str, Any]:
        """Keep the countdown alive while the wearer is typing (at most max_total seconds overall)."""
        with self._condition:
            if self._pending == "wearer" and self._deadline is not None:
                now = time.monotonic()
                self._deadline = min(
                    max(self._deadline, now + seconds),
                    self._wearer_started + max_total,
                )
                self._condition.notify_all()
            return self.snapshot()

    def assess(self, user_type: Any, bpm: Any, baseline: Any = None) -> dict[str, Any]:
        """What does this heart rate mean for this kind of user? Used by the jury panel."""
        if isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not 20 <= bpm <= 250:
            raise ValueError("BPM must be a number between 20 and 250")
        if user_type == "normal":
            low, high = EmergencyDetector(profile=self._base_profile).active_range()
        elif user_type == "patient":
            # Calibration only accepts readings within the learner's floor/ceiling, and the
            # simulated readings wander a few BPM around the baseline, so stay clear of the ceiling.
            if (
                isinstance(baseline, bool)
                or not isinstance(baseline, (int, float))
                or not JURY_BASELINE_MIN <= baseline <= JURY_BASELINE_MAX
            ):
                raise ValueError(
                    f"the usual resting BPM must be between {JURY_BASELINE_MIN} and {JURY_BASELINE_MAX}"
                )
            rng = random.Random(7)
            learner = AutoBaselineLearner()
            hr = float(baseline)
            profile = None
            try:
                for _ in range(600):
                    hr = baseline + 0.8 * (hr - baseline) + rng.gauss(0, 1.5)
                    result = learner.feed(hr)
                    if result["converged"]:
                        profile = result["profile"]
                        break
            except Exception as error:
                raise ValueError(f"calibration failed ({type(error).__name__})") from None
            if profile is None:
                raise ValueError("could not learn a resting range from that baseline")
            low, high = profile.rest_min_bpm, profile.rest_max_bpm
        else:
            raise ValueError("user_type must be 'normal' or 'patient'")
        verdict = "high" if bpm > high else "low" if bpm < low else "normal"
        return {"user_type": user_type, "bpm": bpm, "range": [low, high], "verdict": verdict}

    def respond_approval(
        self, approved: bool, hospital_index: int | None = None
    ) -> dict[str, Any]:
        with self._condition:
            if self._pending != "approval":
                raise ValueError("there is no active approval request")
            if self._approval_channel != "browser":
                raise RuntimeError("the emergency contact approves this call on their phone")
            if not isinstance(approved, bool):
                raise ValueError("approved must be a boolean")
            if approved:
                if (
                    not isinstance(hospital_index, int)
                    or isinstance(hospital_index, bool)
                    or hospital_index < 0
                    or hospital_index >= len(self._hospitals)
                ):
                    raise ValueError("select a hospital from the offered list")
                self._approval_response = ApprovalResult(
                    True, self._hospitals[hospital_index]
                )
            else:
                self._approval_response = ApprovalResult(False, note="refused in simulator")
            self._pending = None
            self._condition.notify_all()
            return self.snapshot()

    def _note_quiet(self, decision: Decision, timestamp: datetime) -> None:
        """Log (only) when the wearer is deliberately not asked: exercise or recovery within the
        limits, the start of a silent watch, and a pulse back in range during that watch. Once
        per change, with no personal data. A failed write never stops monitoring."""
        key = decision.reason if decision.reason in QUIET_NOTES else None
        note = QUIET_NOTES.get(key) if key is not None else None
        if decision.reason in ("within_range", "recovering") and self._quiet_last == "watching_gap":
            key, note = "back_to_expected", QUIET_BACK_TO_EXPECTED
        elif decision.reason == "within_range":
            if self._quiet_last == "watching_silently":
                key, note = "back_in_range", QUIET_BACK_IN_RANGE
            else:
                self._quiet_last = None
        elif decision.status in ("alert", "alert_open"):
            self._quiet_last = None
        if note is None or key == self._quiet_last:
            return
        self._quiet_last = None if key in ("back_in_range", "back_to_expected") else key
        entry = {
            "time": timestamp.isoformat(),
            "event": key,
            "note": note,
            "hr_bpm": round(decision.hr_bpm) if decision.hr_bpm is not None else None,
        }
        self._quiet_log = (self._quiet_log + [entry])[-20:]
        print(f"[monitoring] {note} ({entry['hr_bpm']} BPM)", flush=True)
        if key in ("recovering", "back_in_range", "back_to_expected"):
            self.history.add("recovery", note, decision.hr_bpm, timestamp)
        try:
            path = self.log_path.parent / "monitoring.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
        except OSError:
            pass

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            remaining = (
                max(0.0, self._deadline - time.monotonic())
                if self._deadline is not None
                else None
            )
            learner = self._learner
            result = self._case_result
            return {
                "mode": self._mode,
                "phase": self._phase,
                "detector_status": (
                    self._last_decision.status if self._last_decision else "normal"
                ),
                "reason": self._last_decision.reason if self._last_decision else "waiting",
                "message": self._last_decision.message if self._last_decision else "",
                "hr_bpm": round(self._last_hr, 1) if self._last_hr is not None else None,
                "direct_reading": self._last_direct,
                "share_location": self._share_location,
                "movement_g": (
                    round(self._last_movement, 3)
                    if self._last_movement is not None
                    else None
                ),
                "quality": self._last_quality,
                "window_time": self._last_window_time,
                "prompt": self._prompt,
                "countdown_seconds": remaining,
                "hospitals": [
                    {
                        "name": hospital.name,
                        "distance_km": hospital.distance_km,
                        "emergency": hospital.emergency,
                    }
                    for hospital in self._hospitals
                ],
                "calibration": (
                    {
                        "count": len(learner.samples),
                        "minimum": learner.min_samples,
                        "stable_streak": learner._stable_streak,
                        "required_stable_steps": learner.stable_steps_required,
                        "skipped": self._calibration_skipped,
                        "converged": self._profile is not None,
                    }
                    if learner is not None
                    else None
                ),
                "limits": {
                    "rest_min_bpm": self.detector.active_range()[0],
                    "rest_max_bpm": self.detector.active_range()[1],
                    "persist_seconds": self.detector.active_persist_seconds(),
                },
                "profile": (
                    {
                        "label": self._profile.label,
                        "rest_min_bpm": self._profile.rest_min_bpm,
                        "rest_max_bpm": self._profile.rest_max_bpm,
                    }
                    if self._profile is not None
                    else None
                ),
                "result": (
                    {
                        "outcome": result.outcome.value,
                        "hospital": result.hospital.name if result.hospital else None,
                        "call_script": self._call_script,
                        "plan": [
                            {
                                "name": step.name,
                                "status": step.status,
                                "detail": step.detail,
                            }
                            for step in result.plan
                        ],
                        "planner": result.planner,
                        "proposed_plan": result.proposed_plan,
                        "decisions": [
                            {"action": d.action, "source": d.source, "reason": d.reason}
                            for d in result.decisions
                        ],
                    }
                    if result is not None
                    else None
                ),
                "error": self._case_error,
                "audit_error": self._audit_error,
                "notifications": (
                    f"contacts: {self.sms.channels}"
                    if isinstance(self.sms, ContactAlertSender)
                    else "ntfy opt-in"
                    if isinstance(self.sms, NtfyNotifier)
                    else "dry-run; nothing sent"
                ),
                "notification_url": (
                    self.sms.url if isinstance(self.sms, NtfyNotifier)
                    else self.sms.ntfy.url
                    if isinstance(self.sms, ContactAlertSender) and self.sms.ntfy is not None
                    else None
                ),
                "approval_channel": self._approval_channel,
                "approval_url": self.phone_approval.url if self.phone_approval is not None else None,
                "approval_warning": self._approval_warning,
                "channel_notes": self.channel_notes,
                "call_mode": (
                    "real call to the team's test phone (stands in for the hospital)"
                    + ("; Twilio trial: it plays Twilio's sample message" if self._call_is_trial() else "")
                    if self._call_is_real()
                    else "dry-run; no phone call is made"
                ),
                "call_is_real": self._call_is_real(),
                "location": (
                    {
                        "lat": self._current_location.lat,
                        "lon": self._current_location.lon,
                        "source": self._current_location.source,
                    }
                    if self._current_location is not None
                    else None
                ),
                "llm": self.assistant.status(),
                # Default or a PPG-DaLiA subject: expected vs actual pulse (no subject details).
                "person": self.personal.summary(self._last_hr),
                "context": {
                    "judge": "llm" if self.detector.judge is not None else "code",
                    "facts": self.detector.facts.to_dict() if self.detector.facts else None,
                    "judgement": (
                        self.detector.judgement.to_dict() if self.detector.judgement else None
                    ),
                    # the facts the judgement above was based on (the live ones move on)
                    "judgement_facts": (
                        self.detector.judgement_facts.to_dict()
                        if self.detector.judgement_facts else None
                    ),
                    "quiet_log": list(self._quiet_log),
                },
                "agent": self._agent_trace,
                "response_interpretation": {
                    "source": self._response_source,
                    "warning": self._response_warning,
                },
            }

    def _record_agent_trace(self, result) -> None:
        """Keep the goal, the proposed plan and every decision for the watch page."""
        trace = {
            "goal": GOAL,
            "planner": result.planner,
            "proposed_plan": list(result.proposed_plan),
            "decisions": [
                {"action": d.action, "source": d.source, "reason": d.reason}
                for d in result.decisions
            ],
        }
        with self._condition:
            self._agent_trace = trace
            self._condition.notify_all()

    def _run_agent(self, alert: AlertInfo) -> None:
        with self._condition:
            self._agent_trace = None
            self._approved_on_phone = False
        try:
            # start the hospital search now, while the wearer countdown is running
            location = self._get_location()
            if location is not None and hasattr(self.finder, "prefetch"):
                self.finder.prefetch(location)
            agent = EmergencyAgent(
                self.finder,
                self.sms,
                self.caller,
                self.interaction,
                replace(self.settings, location=location),
                test_mode=True,
                assistant=self.assistant,
                location_provider=self._get_location,
                planner=make_planner(self.assistant, os.environ.get("AGENT_PLANNER", "")),
                on_progress=self._record_agent_trace,
            )
            calls = getattr(self.caller, "calls", None)
            calls_before = len(calls) if calls is not None else 0
            result = agent.handle(alert)
            print(
                f"Case {result.case_id}: planner={result.planner}; "
                f"plan: {' -> '.join(result.proposed_plan)}\n  decisions: "
                + " -> ".join(f"{d.action} ({d.source})" for d in result.decisions)
                + f"\n  outcome: {result.outcome.value}",
                flush=True,
            )
            call_script = (
                calls[-1][1] if calls is not None and len(calls) > calls_before else None
            )
            if result.outcome == Outcome.HOSPITAL_CALLED:
                if self._call_is_real():
                    detail = (
                        "REAL call placed to the team's test phone, which stands in for "
                        f"{result.hospital.name}; the hospital itself was not called"
                        + ("; Twilio trial: the phone plays Twilio's sample message"
                           if self._call_is_trial() else "")
                    )
                else:
                    detail = "DRY RUN: approval recorded; no phone call was made"
                for step in result.plan:
                    if step.name == "call_hospital" and step.status == "done":
                        step.detail = detail
            self._confirm_call_result(result)
            self.history.add("case_end", result.outcome.value)
            audit_error = None
            try:
                write_case(result, alert, self.log_path)
            except OSError as error:
                audit_error = f"audit log could not be written ({type(error).__name__})"
            with self._condition:
                self._case_result = result
                self._call_script = call_script
                self._audit_error = audit_error
                self._phase = "complete"
                self._pending = None
                self._deadline = None
                self._prompt = ""
                self._hospitals = []
                self._condition.notify_all()
        except Exception as error:
            self.history.add("case_end", f"workflow failed ({type(error).__name__})")
            with self._condition:
                self._case_error = f"emergency workflow failed ({type(error).__name__})"
                self._phase = "error"
                self._pending = None
                self._deadline = None
                self._prompt = ""
                self._hospitals = []
                self._condition.notify_all()

    def _watch_phone_approval(self, round_number: int, text: str, hospitals: list[Hospital]) -> None:
        """Send the approval request to the contact's phone and wait for a button press."""
        request = self.phone_approval

        def still_waiting() -> bool:
            return self._pending == "approval" and self._approval_round == round_number

        try:
            request.publish(text, hospitals, self._approval_location_text())
        except Exception as error:  # ntfy unreachable: let a person approve in the browser instead
            with self._condition:
                if still_waiting():
                    self._approval_channel = "browser"
                    self._approval_warning = (
                        f"phone approval could not be sent ({type(error).__name__}); "
                        "approve in the browser"
                    )
                    self._condition.notify_all()
            return
        while True:
            with self._condition:
                if not still_waiting():
                    return
            answer = request.poll()  # network call: outside the lock
            confirmation = None
            with self._condition:
                if not still_waiting():
                    return
                if answer == "no":
                    self._approval_response = ApprovalResult(
                        False, note="refused by the emergency contact on their phone"
                    )
                    confirmation = "Refused. No call will be made."
                elif isinstance(answer, int) and 0 <= answer < len(hospitals):
                    self._approval_response = ApprovalResult(True, hospitals[answer])
                    self._approved_on_phone = True
                    if self._call_is_real():  # the result follows in a second message
                        confirmation = (
                            f"Approved: {hospitals[answer].name}. Calling the team's test phone "
                            "now (it stands in for the hospital); the result follows."
                        )
                    else:
                        confirmation = f"Approved: {hospitals[answer].name} (dry run: no real call)."
                if confirmation is None:
                    self._condition.wait(POLL_SECONDS)
                    continue
                self._pending = None
                self._condition.notify_all()
            request.confirm(confirmation)
            return

    def _call_is_real(self) -> bool:
        """True when an approved call really rings the team's test phone, not a dry run."""
        return isinstance(self.caller, TwilioTestCaller)

    def _call_is_trial(self) -> bool:
        """True when the real call uses the Twilio trial template (Twilio's own message)."""
        return self._call_is_real() and bool(getattr(self.caller, "trial", False))

    def _confirm_call_result(self, result: CaseResult) -> None:
        """After a phone approval and a real call attempt, tell the contact what happened."""
        with self._condition:
            approved_on_phone = self._approved_on_phone
        if not approved_on_phone or self.phone_approval is None or not self._call_is_real():
            return
        step = next((s for s in result.plan if s.name == "call_hospital"), None)
        if result.outcome == Outcome.HOSPITAL_CALLED and result.hospital is not None:
            text = (
                f"Call placed: the team's test phone was called for {result.hospital.name}. "
                "The hospital itself was not called."
            )
        elif result.outcome == Outcome.CALL_FAILED:
            reason = step.detail if step is not None and step.detail else "unknown error"
            text = f"The call was NOT placed: {reason}."
        else:
            return
        try:
            self.phone_approval.confirm(text)
        except Exception:
            pass  # the case result is already recorded; a failed notice must not break it

    def _worker_running(self) -> bool:
        return self._agent_thread is not None and self._agent_thread.is_alive()

    def _get_location(self) -> Location | None:
        with self._condition:
            return self._current_location

    def share_location(self, share: Any) -> dict[str, Any]:
        """The page's consent checkbox: True puts a map link in the contact's ntfy alert."""
        if not isinstance(share, bool):
            raise ValueError("share must be true or false")
        with self._condition:
            self._share_location = share
        save_consent(self.consent_path, share)
        return self.snapshot()

    def _approval_location_text(self) -> str:
        """The location line of the contact's ntfy approval request. ntfy topics are public, so
        the map link goes there only with the wearer's consent (the checkbox on the page)."""
        with self._condition:
            location, share = self._current_location, self._share_location
        if location is None:
            return "Wearer's location: not available (location is turned off on the wearer's device)."
        if not share:
            return "Wearer's location: not shared (the wearer did not agree to send it)."
        return location_line(location)

    def _shared_location_line(self) -> str | None:
        """The map line for the ntfy alert: the same position the hospital search uses, and only
        with the wearer's consent."""
        with self._condition:
            if not self._share_location or self._current_location is None:
                return None
            return location_line(self._current_location)


def build_handler(runtime: SimulatorRuntime) -> type[SimpleHTTPRequestHandler]:
    class SimulatorHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(SIMULATOR_DIR), **kwargs)

        def _trusted_request(self, needs_json: bool) -> bool:
            """Refuse requests that other web pages could send to this local server.

            - Host must name this machine (blocks DNS-rebinding pages). Any port is accepted,
              because Docker may publish the server on a different port than it listens on.
            - A browser Origin, when sent, must be this same page (blocks other sites).
            - POST bodies must be declared JSON: a cross-site page cannot send that without a
              CORS preflight, which this server never approves.
            """
            host = (self.headers.get("Host") or "").strip().lower()
            try:
                hostname = urlsplit(f"//{host}").hostname if host else None
            except ValueError:
                hostname = None
            if hostname not in LOCAL_HOSTNAMES:
                self._send_json(403, {"error": "requests must be addressed to the local server"})
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin != f"http://{host}":
                self._send_json(403, {"error": "cross-site requests are not allowed"})
                return False
            if needs_json:
                content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if content_type != "application/json":
                    self._send_json(415, {"error": "Content-Type must be application/json"})
                    return False
            return True

        def do_GET(self) -> None:
            if not self._trusted_request(needs_json=False):
                return
            if urlsplit(self.path).path == "/api/state":
                self._send_json(200, runtime.snapshot())
                return
            if urlsplit(self.path).path == "/api/history":
                self._send_json(200, runtime.history.recent())
                return
            super().do_GET()

        def do_POST(self) -> None:
            if not self._trusted_request(needs_json=True):
                return
            path = urlsplit(self.path).path
            try:
                body = self._read_json()
                if path == "/api/window":
                    location = self._parse_location(body.pop("location", None))
                    direct_bpm = body.pop("direct_bpm", None)
                    payload = json.dumps(body, allow_nan=False)
                    window = SensorWindow.from_json(payload)
                    response = runtime.process_window(window, location, direct_bpm)
                elif path == "/api/mode":
                    response = runtime.select_mode(body.get("mode"))
                elif path == "/api/person":
                    response = runtime.select_person(body.get("person"))
                elif path == "/api/wearer-response":
                    response = runtime.respond_wearer(
                        body.get("kind"),
                        body.get("reason", ""),
                        body.get("text", ""),
                    )
                elif path == "/api/wearer-activity":
                    response = runtime.extend_wearer()
                elif path == "/api/assess":
                    response = runtime.assess(
                        body.get("user_type"), body.get("bpm"), body.get("baseline")
                    )
                elif path == "/api/hospital-approval":
                    response = runtime.respond_approval(
                        body.get("approved"), body.get("hospital_index")
                    )
                elif path == "/api/history/clear":
                    response = runtime.history.clear()
                elif path == "/api/share-location":
                    response = runtime.share_location(body.get("share"))
                elif path == "/api/reset":
                    response = runtime.reset()
                elif path == "/api/clear-case":
                    response = runtime.clear_case()
                else:
                    self._send_json(404, {"error": "unknown API endpoint"})
                    return
                self._send_json(200, response)
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self._send_json(400, {"error": str(error)})
            except RuntimeError as error:
                self._send_json(409, {"error": str(error)})

        def _read_json(self) -> dict[str, Any]:
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError as error:
                raise ValueError("invalid Content-Length") from error
            if size <= 0 or size > MAX_BODY_BYTES:
                raise ValueError("request body must be between 1 byte and 1 MB")
            try:
                body = json.loads(self.rfile.read(size))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError("request body must be valid JSON") from error
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            return body

        @staticmethod
        def _parse_location(value: Any) -> Location | None:
            if value is None:
                return None
            if not isinstance(value, dict) or set(value) != {"lat", "lon", "source"}:
                raise ValueError("location must contain exactly lat, lon and source")
            lat, lon, source = value["lat"], value["lon"], value["source"]
            if (
                isinstance(lat, bool)
                or isinstance(lon, bool)
                or not isinstance(lat, (int, float))
                or not isinstance(lon, (int, float))
                or not isinstance(source, str)
            ):
                raise ValueError("location fields have invalid types")
            return Location(float(lat), float(lon), source)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            if urlsplit(self.path).path.startswith("/api/"):
                return
            super().log_message(format, *args)

    return SimulatorHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local APEX smartwatch simulator bridge.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to listen on (default 127.0.0.1). Docker uses 0.0.0.0 inside the "
        "container; publish it only on the host's 127.0.0.1.",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    runtime = SimulatorRuntime.create_default()
    server = ThreadingHTTPServer(
        (args.host, args.port), build_handler(runtime)
    )
    server.daemon_threads = True
    print(f"Simulator: http://127.0.0.1:{args.port}", flush=True)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"Listening on {args.host}; the page must still be opened as localhost or 127.0.0.1.")
    print("Synthetic sensor data only. A real hospital is never called.")
    print(f"Approved hospital call: {runtime.snapshot()['call_mode']}")
    planner = make_planner(runtime.assistant, os.environ.get("AGENT_PLANNER", "")).name
    print(
        "Agent planner: "
        + ("local LLM picks each step from the allowed actions (fixed plan as fallback)"
           if planner == "llm" else "fixed plan"),
        flush=True,
    )
    print(
        "Before checking the wearer: "
        + ("local LLM reads the facts and may watch quietly for 30 s (code rules first)"
           if runtime.detector.judge is not None else "code rules only, check at 30 s"),
        flush=True,
    )
    if isinstance(runtime.sms, ContactAlertSender):
        print(f"Emergency contacts are told by: {runtime.sms.channels}")
    elif isinstance(runtime.sms, NtfyNotifier):
        print(f"ntfy test notifications are enabled for: {runtime.sms.url}")
    else:
        print("Emergency contacts: dry run (nothing is sent). Approval is given in the browser.")
    if runtime.phone_approval is not None:
        print(f"The contact approves the hospital call on their phone: {runtime.phone_approval.url}")
    for note in runtime.channel_notes:
        print(f"Note: {note}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping simulator.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
