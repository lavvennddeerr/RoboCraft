"""Check one real tool at a time, outside the agent.

    python -m ai_agent.check_tools hospitals            nearest hospitals from OpenStreetMap
    python -m ai_agent.check_tools hospitals 32.55 35.85    for another position
    python -m ai_agent.check_tools sms                  send ONE real test SMS (asks first)
    python -m ai_agent.check_tools twilio               check the Twilio setup; sends nothing

Run these on your own computer: the map service and Twilio need internet and your .env.
"""

from __future__ import annotations

import os
import sys

from ai_agent.models import PHONE_PATTERN, Contact, Location, ToolError, mask_phone
from ai_agent.settings import load_settings
from ai_agent.tools import OpenStreetMapFinder, TwilioSmsSender


def check_hospitals(args: list[str]) -> None:
    settings = load_settings()
    location = Location(float(args[0]), float(args[1]), "manual") if len(args) == 2 else settings.location
    print(f"Searching near {location.lat}, {location.lon} ({location.source}) ...")
    hospitals = OpenStreetMapFinder().find(location, limit=8)
    print(f"{len(hospitals)} hospital(s), nearest first:")
    for hospital in hospitals:
        flag = {True: "emergency=yes", False: "emergency=no", None: "emergency tag missing"}[hospital.emergency]
        print(f"  {hospital.distance_km:>6} km  {hospital.name}  | {flag} | phone: {hospital.phone or 'missing'}")
    print("Check a few against a real map. Map data is volunteer-made and can be incomplete.")


def check_sms() -> None:
    settings = load_settings()
    number = settings.contacts[0].phone if settings.contacts else os.environ.get("TEST_PHONE_NUMBER", "")
    if not number:
        sys.exit("Put CONTACTS=Name:+962... or TEST_PHONE_NUMBER=+962... in .env first.")
    contact = Contact(settings.contacts[0].name if settings.contacts else "Test contact", number)
    if input(f"Send ONE test SMS to {mask_phone(number)}? type yes: ").strip().lower() != "yes":
        sys.exit("Not sent.")
    sid = TwilioSmsSender().send(contact, "TEST from the RoboCraft APEX prototype. Not a real emergency.")
    print(f"Sent (Twilio message id {sid}). Check the phone.")


# Countries whose voice-call permission is checked automatically (calling code -> ISO code).
VOICE_COUNTRIES = {"962": "JO", "1": "US", "44": "GB", "966": "SA", "971": "AE", "20": "EG"}


def check_twilio(client=None, env=os.environ) -> bool:
    """Read-only check of everything the simulator needs from Twilio. Sends and calls nothing."""
    load_settings()  # loads .env into the environment
    problems = 0

    def report(ok: bool, text: str) -> None:
        nonlocal problems
        problems += 0 if ok else 1
        print(f"  [{'ok' if ok else '!!'}] {text}")

    print("Twilio setup (read-only: nothing is sent, nobody is called)")
    keys = ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER")
    missing = [key for key in keys if not env.get(key)]
    report(not missing, "keys in .env" + (f": missing {', '.join(missing)}" if missing else ""))
    if missing:
        return False

    calls_wanted = (env.get("TWILIO_VOICE_ALERTS") or "").strip().lower() == "true" or bool(
        (env.get("HOSPITAL_TEST_NUMBER") or "").strip()
    )
    numbers = {}
    contacts = (env.get("CONTACTS") or "").strip()
    if contacts:
        try:
            from ai_agent.settings import parse_contacts

            for contact in parse_contacts(contacts):
                numbers[f"contact {contact.name}"] = contact.phone
        except ValueError as error:
            report(False, f"CONTACTS: {error}")
    elif env.get("TEST_PHONE_NUMBER"):
        numbers["emergency contact (TEST_PHONE_NUMBER)"] = env["TEST_PHONE_NUMBER"].strip()
    else:
        report(False, "no emergency contact: set TEST_PHONE_NUMBER (or CONTACTS)")
    if env.get("HOSPITAL_TEST_NUMBER"):
        numbers["hospital stand-in (HOSPITAL_TEST_NUMBER)"] = env["HOSPITAL_TEST_NUMBER"].strip()
    else:
        print("  [--] HOSPITAL_TEST_NUMBER not set: the approved hospital call stays a dry run")
    for label, number in numbers.items():
        report(bool(PHONE_PATTERN.match(number)), f"{label} {mask_phone(number)} format +<country><number>")

    try:
        if client is None:
            from twilio.rest import Client

            client = Client(env["TWILIO_ACCOUNT_SID"], env["TWILIO_AUTH_TOKEN"])
        account = client.api.v2010.accounts(env["TWILIO_ACCOUNT_SID"]).fetch()
    except Exception as error:  # wrong SID/token, no internet ...
        report(False, f"cannot sign in to Twilio ({type(error).__name__}); check SID and token")
        return False
    report(account.status == "active", f"account status: {account.status}")
    trial = account.type == "Trial"
    if trial:
        print("  [--] account type: Trial: only verified numbers, messages start with a trial notice")
        verified = {item.phone_number for item in client.outgoing_caller_ids.list(limit=100)}
        for label, number in numbers.items():
            ok = number in verified
            report(ok, f"{label} {mask_phone(number)} " + ("is verified" if ok else
                   "is NOT verified (verify it in Console > Phone Numbers > Verified Caller IDs)"))
    else:
        print(f"  [ok] account type: {account.type}")

    sender = env["TWILIO_FROM_NUMBER"].strip()
    owned = [n for n in client.incoming_phone_numbers.list(limit=100) if n.phone_number == sender]
    if not owned:
        report(False, f"TWILIO_FROM_NUMBER {mask_phone(sender)} is not a number of this account")
    else:
        capabilities = owned[0].capabilities or {}
        report(bool(capabilities.get("sms")), f"TWILIO_FROM_NUMBER {mask_phone(sender)} can send SMS")
        if calls_wanted:
            report(bool(capabilities.get("voice")), f"TWILIO_FROM_NUMBER {mask_phone(sender)} can make calls")

    voice_alerts = (env.get("TWILIO_VOICE_ALERTS") or "").strip().lower() == "true"
    print(f"  [--] voice call to the emergency contact: {'on' if voice_alerts else 'off (SMS only)'}")
    for label, number in numbers.items():
        if not (voice_alerts or label.startswith("hospital")):
            continue  # SMS only: no calls to this number
        digits = number.lstrip("+")
        code = next((c for c in sorted(VOICE_COUNTRIES, key=len, reverse=True) if digits.startswith(c)), None)
        if code is None:
            print(f"  [--] {label}: check Voice geo permissions for its country in the console")
            continue
        try:
            permission = client.voice.v1.dialing_permissions.countries(VOICE_COUNTRIES[code]).fetch()
            report(bool(permission.low_risk_numbers_enabled),
                   f"{label}: calls to {VOICE_COUNTRIES[code]} allowed (Voice geo permissions)")
        except Exception as error:
            print(f"  [--] {label}: could not read Voice geo permissions ({type(error).__name__})")
    print("  [--] SMS geo permissions cannot be read through the API: in the Twilio console open")
    print("       Messaging > Settings > Geo permissions and tick each contact's country (e.g. Jordan).")
    print("All checks passed." if problems == 0 else f"{problems} problem(s) to fix before the demo.")
    return problems == 0


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("hospitals", "sms", "twilio"):
        sys.exit(__doc__)
    if sys.argv[1] == "twilio":
        sys.exit(0 if check_twilio() else 1)
    try:
        check_hospitals(sys.argv[2:]) if sys.argv[1] == "hospitals" else check_sms()
    except ToolError as error:
        sys.exit(f"Failed: {error}")


if __name__ == "__main__":
    main()
