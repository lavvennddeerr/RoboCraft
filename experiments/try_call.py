
"""Manual test: Twilio trial Voice Text-to-Speech template."""

import os
import sys

from dotenv import load_dotenv
from twilio.base.exceptions import TwilioRestException
from twilio.rest import Client

load_dotenv()

REQUIRED = [
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_FROM_NUMBER",
    "TEST_PHONE_NUMBER",
]

missing = [name for name in REQUIRED if not os.getenv(name)]
if missing:
    sys.exit(f"Missing in .env: {', '.join(missing)}")

client = Client(
    os.environ["TWILIO_ACCOUNT_SID"],
    os.environ["TWILIO_AUTH_TOKEN"]
)

try:
    call = client.calls.create(
        to=os.environ["TEST_PHONE_NUMBER"],
        from_=os.environ["TWILIO_FROM_NUMBER"],
        url="https://webhooks.twilio.com/v1/Voice/Template/voice_text_to_speech"
    )

    print(f"Call requested. Status: {call.status}")
    print(f"Call SID: {call.sid}")

except TwilioRestException as error:
    sys.exit(f"Twilio error {error.code}: {error.msg}")
