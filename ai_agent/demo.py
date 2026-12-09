"""Run the whole chain on generated signals: window -> pulse -> detector -> agent.

    python -m ai_agent.demo            offline dry run: nothing is sent or called, hospitals are FAKE
    python -m ai_agent.demo --osm      real hospitals from OpenStreetMap (needs internet)
    python -m ai_agent.demo --sms      also send REAL test SMS to your saved contacts (Twilio)
    python -m ai_agent.demo --console  one live case where YOU answer the questions in the terminal
    python -m ai_agent.demo --log      also append each case to logs/cases.jsonl

The phone call to a hospital is always a dry run for now.
"""

from __future__ import annotations
from ai_agent.models import AlertInfo, Contact, Location, PatientProfile, ToolError
import argparse
import os
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from ai_agent.agent import EmergencyAgent, Outcome, format_plan, write_case
from ai_agent.detector import EmergencyDetector, reading_from_window
from ai_agent.interaction import (
    ApprovalResult,
    ConsoleInteraction,
    ScriptedInteraction,
    UserResponse,
)
from ai_agent.models import AlertInfo, Contact, Location, ToolError
from ai_agent.settings import Settings, load_settings
from ai_agent.tools import (
    DryRunCaller,
    DryRunSmsSender,
    OpenStreetMapFinder,
    SampleHospitalFinder,
    TwilioSmsSender,
)


class BrokenFinder:
    def find(self, location: Location, limit: int = 5):
        raise ToolError("map service unreachable (simulated failure)")


def make_alert(profile: PatientProfile | None = None) -> AlertInfo:
    """Feed generated 'fast pulse while resting' windows to the detector until it alerts."""
    from data_processing.hr_estimator import HeartRateEstimator
    from data_processing.synthetic import SCENARIOS, make_window

    estimator = HeartRateEstimator()
    detector = EmergencyDetector(profile=profile)
    start = datetime.now(timezone.utc)
    for index in range(100):
        stamp = (start + timedelta(seconds=2 * index)).isoformat()
        reading = reading_from_window(
            make_window(**SCENARIOS["high_hr_at_rest"], seed=index, timestamp=stamp),
            estimator,
        )
        decision = detector.update(reading)
        if decision.status == "alert":
            range_info = (
                f" [profile '{profile.label}': {profile.rest_min_bpm:.0f}-{profile.rest_max_bpm:.0f} BPM]"
                if profile is not None
                else ""
            )
            print(
                f"Detector: ALERT after {2 * index} s of generated 'fast pulse at rest' "
                f"(pulse {reading.hr_bpm:.0f} BPM){range_info}"
            )
            safe_range = (
                (profile.rest_min_bpm, profile.rest_max_bpm) if profile is not None else None
            )
            return AlertInfo(
                reading.time,
                reading.hr_bpm,
                decision.seconds_abnormal,
                safe_range=safe_range,
            )
    sys.exit("The detector did not alert on the generated signal. Check the model with: python -m ai_agent.detector")

def show(title: str, agent: EmergencyAgent, alert: AlertInfo, sms: DryRunSmsSender | None, caller: DryRunCaller, log: bool, details: bool = True) -> Outcome:
    print(f"\n=== {title}")
    result = agent.handle(alert)
    print(format_plan(result.plan))
    print(f"  -> outcome: {result.outcome.value}")
    if details and sms is not None and sms.sent:
        print(f"  (dry run) SMS to {len(sms.sent)} contact(s). Text: {sms.sent[0][1]}")
    if details and caller.calls:
        print(f"  (dry run) call script: {caller.calls[-1][1]}")
    if log:
        write_case(result, alert)
    return result.outcome


def real_or_fake_contacts(settings: Settings, real_sms: bool) -> Settings:
    if settings.contacts:
        return settings
    number = os.environ.get("TEST_PHONE_NUMBER", "")
    if real_sms and number:
        return replace(settings, contacts=(Contact("Test contact", number),))
    return replace(settings, contacts=(Contact("Demo contact", "+962790000000"),))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--osm", action="store_true", help="real hospitals from OpenStreetMap")
    parser.add_argument("--sms", action="store_true", help="send real test SMS with Twilio")
    parser.add_argument("--console", action="store_true", help="answer the questions yourself")
    parser.add_argument("--log", action="store_true", help="append cases to logs/cases.jsonl")
    args = parser.parse_args()

    settings = real_or_fake_contacts(load_settings(), args.sms)
    finder = OpenStreetMapFinder() if args.osm else SampleHospitalFinder()
    print("Hospitals:", "REAL (OpenStreetMap)" if args.osm else "FAKE sample hospitals (offline demo)")
    print("SMS      :", "REAL (Twilio)" if args.sms else "dry run, nothing is sent")
    print("Hospital call: dry run, nothing is called")
    print(f"Location : {settings.location.lat}, {settings.location.lon} ({settings.location.source})")
    alert = make_alert(settings.patient_profile)
    
    sms = TwilioSmsSender() if args.sms else DryRunSmsSender()
    dry_sms = sms if isinstance(sms, DryRunSmsSender) else None

    if args.console:
        caller = DryRunCaller()
        agent = EmergencyAgent(finder, sms, caller, ConsoleInteraction(), settings)
        show("Live case: you answer", agent, alert, dry_sms, caller, args.log)
        return

    cases = [
        ("1. The wearer cancels: was exercising", finder, ScriptedInteraction(wearer=UserResponse("dismiss", "I was exercising"))),
        ("2. No answer; a person approves the nearest hospital", finder, ScriptedInteraction(approve_number=1)),
        ("3. No answer; a person changes the hospital to the 2nd", finder, ScriptedInteraction(approve_number=2)),
        ("4. No answer; the person refuses the call", finder, ScriptedInteraction(approval=ApprovalResult(False, note="not needed"))),
        ("5. No answer; nobody approves in time", finder, ScriptedInteraction()),
        ("6. No answer; the map service is down", BrokenFinder(), ScriptedInteraction(approve_number=1)),
    ]
    for title, case_finder, interaction in cases:
        caller = DryRunCaller()
        if isinstance(sms, DryRunSmsSender):
            sms.sent.clear()
        agent = EmergencyAgent(case_finder, sms, caller, interaction, settings)
        show(title, agent, alert, dry_sms, caller, args.log, details=title.startswith("2."))


if __name__ == "__main__":
    main()
