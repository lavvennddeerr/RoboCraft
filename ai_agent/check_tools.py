"""Check one real tool at a time, outside the agent.

    python -m ai_agent.check_tools hospitals            nearest hospitals from OpenStreetMap
    python -m ai_agent.check_tools hospitals 32.55 35.85    for another position
    python -m ai_agent.check_tools sms                  send ONE real test SMS (asks first)

Run these on your own computer: the map service and Twilio need internet and your .env.
"""

from __future__ import annotations

import os
import sys

from ai_agent.models import Contact, Location, ToolError, mask_phone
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


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("hospitals", "sms"):
        sys.exit(__doc__)
    try:
        check_hospitals(sys.argv[2:]) if sys.argv[1] == "hospitals" else check_sms()
    except ToolError as error:
        sys.exit(f"Failed: {error}")


if __name__ == "__main__":
    main()
