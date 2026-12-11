"""Run the whole chain on generated signals: window -> pulse -> detector -> agent.

    python -m ai_agent.demo --console          one case where YOU answer and approve (start here)
    python -m ai_agent.demo --phone            approve with buttons in the notification on a phone
    python -m ai_agent.demo --phone --call     ... then a REAL Twilio call to the team's test phone
    python -m ai_agent.demo                    six scripted cases
    python -m ai_agent.demo --console --call   also place a REAL call to the team's test phone
    python -m ai_agent.demo --offline          no internet: FAKE hospitals, nothing is sent
    python -m ai_agent.demo --lat 31.95 --lon 35.91   use another (simulated) position
    python -m ai_agent.demo --log              also append each case to logs/cases.jsonl

By default the map (OpenStreetMap) and the notification (ntfy.sh) are REAL and need no key.
A hospital is never called.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from ai_agent.agent import CaseResult, EmergencyAgent, Outcome, format_plan, write_case
from ai_agent.detector import EmergencyDetector, reading_from_window
from ai_agent.interaction import (
    ApprovalResult,
    ConsoleInteraction,
    ScriptedInteraction,
    UserResponse,
)
from ai_agent.live_tools import (
    FallbackFinder,
    NominatimFinder,
    NtfyNotifier,
    RetryingFinder,
    TwilioTestCaller,
)
from ai_agent.models import AlertInfo, Contact, Location, PatientProfile, ToolError
from ai_agent.ntfy_approval import NtfyApproval, NtfyHospitalAlert
from ai_agent.settings import Settings, load_settings
from ai_agent.tools import (
    DryRunCaller,
    DryRunSmsSender,
    OpenStreetMapFinder,
    SampleHospitalFinder,
    TwilioSmsSender,
)

PLACEHOLDER_PHONE = "+962790000000"  # never dialled or texted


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


def label_honestly(result: CaseResult, sms, caller) -> None:
    """Say in the plan (and the log) exactly what left this computer and what did not."""
    for step in result.plan:
        if step.status != "done":
            continue
        if step.name == "text_contacts":
            if isinstance(sms, DryRunSmsSender):
                step.detail = f"DRY RUN: {result.sms_sent} message(s) prepared, nothing sent"
            elif isinstance(sms, NtfyNotifier):
                step.tool, step.detail = "ntfy", f"REAL notification published: {sms.url}"
        elif step.name == "call_hospital":
            if isinstance(caller, DryRunCaller):
                step.detail = f"DRY RUN: no call made (would be about {result.hospital.name})"
            elif isinstance(caller, NtfyHospitalAlert):
                step.tool, step.detail = "ntfy", f"REAL alert (not a phone call) published: {caller.url}"
            else:
                step.detail = "REAL call requested from Twilio to the team's test phone, not to the hospital"


def show(title: str, agent: EmergencyAgent, alert: AlertInfo, sms: DryRunSmsSender | None, caller, log: bool, details: bool = True) -> Outcome:
    print(f"\n=== {title}")
    result = agent.handle(alert)
    label_honestly(result, agent.sms, caller)
    print(format_plan(result.plan))
    print(f"  -> outcome: {result.outcome.value}")
    if details and sms is not None and sms.sent:
        print(f"  (dry run) message text: {sms.sent[0][1]}")
    if details and caller.calls:
        print(f"  call script: {caller.calls[-1][1]}")
    if log:
        write_case(result, alert)
    return result.outcome


def real_or_fake_contacts(settings: Settings, real_sms: bool) -> Settings:
    if settings.contacts:
        return settings
    number = os.environ.get("TEST_PHONE_NUMBER", "")
    if real_sms:
        if not number:
            sys.exit("--sms needs saved contacts or TEST_PHONE_NUMBER in .env")
        return replace(settings, contacts=(Contact("Test contact", number),))
    return replace(settings, contacts=(Contact("Demo contact", PLACEHOLDER_PHONE),))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--console", action="store_true", help="answer the questions yourself")
    parser.add_argument("--call", action="store_true", help="REAL Twilio call to the team's test phone")
    parser.add_argument("--phone", action="store_true", help="approve with buttons in the ntfy notification")
    parser.add_argument("--offline", action="store_true", help="FAKE hospitals, nothing is sent")
    parser.add_argument("--sms", action="store_true", help="Twilio SMS instead of ntfy (needs a paid account)")
    parser.add_argument("--topic", help="ntfy topic name (default: a new random one)")
    parser.add_argument("--lat", type=float, help="simulated latitude")
    parser.add_argument("--lon", type=float, help="simulated longitude")
    parser.add_argument("--log", action="store_true", help="append cases to logs/cases.jsonl")
    parser.add_argument("--osm", action="store_true", help=argparse.SUPPRESS)  # the default now
    args = parser.parse_args()
    if args.offline and (args.call or args.sms):
        parser.error("--offline cannot be used with --call or --sms")
    if args.phone:
        if args.offline or args.sms:
            parser.error("--phone cannot be used with --offline or --sms")
        args.console = True  # the wearer answers here, the contact on the phone
    if args.call and not args.console:
        parser.error("--call needs --console: a real call needs a real person's approval")
    if (args.lat is None) != (args.lon is None):
        parser.error("give both --lat and --lon")
    if args.lat is not None and not (-90 <= args.lat <= 90 and -180 <= args.lon <= 180):
        parser.error("--lat must be -90..90 and --lon -180..180")
    return args


def main() -> None:
    args = parse_args()
    settings = real_or_fake_contacts(load_settings(), args.sms)
    if args.lat is not None:
        settings = replace(settings, location=replace(settings.location, lat=args.lat, lon=args.lon))

    try:
        if args.sms:
            sms = TwilioSmsSender()
        elif args.offline:
            sms = DryRunSmsSender()
        else:
            sms = NtfyNotifier(args.topic or os.environ.get("NTFY_TOPIC"))
            # the topic is public: no real name, and one notification, not one per contact
            settings = replace(
                settings,
                wearer_name="the wearer",
                contacts=(Contact("Topic subscribers", PLACEHOLDER_PHONE),),
            )
        real_caller = TwilioTestCaller() if args.call else None
    except (ToolError, ImportError) as error:
        sys.exit(f"Cannot start: {error}")

    if args.offline:
        finder = SampleHospitalFinder()
    else:
        services = (OpenStreetMapFinder(timeout=8.0, radii_km=(5, 15)), NominatimFinder())
        finder = RetryingFinder(FallbackFinder(services), waits=(3.0,))
    alert_page = NtfyHospitalAlert(sms.topic) if args.phone and not args.call else None
    dry_sms = sms if isinstance(sms, DryRunSmsSender) else None

    print("Hospitals    :", "OFFLINE, FAKE sample hospitals" if args.offline else "REAL (OpenStreetMap)")
    if isinstance(sms, NtfyNotifier):
        print(f"Notification : REAL (ntfy.sh). Open this page to watch it arrive: {sms.url}")
    else:
        print("Notification :", "REAL SMS (Twilio)" if args.sms else "dry run, nothing is sent")
    if args.phone:
        print("Approval     : buttons in the notification (open the page above on a phone or browser)")
    if alert_page:
        print(f"Hospital call: REAL alert, not a phone call. Stand-in hospital page: {alert_page.url}")
    else:
        print("Hospital call:", "REAL, to the team's test phone" if args.call else "dry run, nothing is called")
    print(f"Location     : {settings.location.lat}, {settings.location.lon} ({settings.location.source})")
    alert = make_alert(settings.patient_profile)

    if args.console:
        caller = real_caller or alert_page or DryRunCaller()
        interaction = NtfyApproval(sms.topic) if args.phone else ConsoleInteraction()
        agent = EmergencyAgent(finder, sms, caller, interaction, settings)
        show("Live case: you answer", agent, alert, dry_sms, caller, args.log)
        return

    print("The answers in these cases are scripted. Use --console to answer yourself.")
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
