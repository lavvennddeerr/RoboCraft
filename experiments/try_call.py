"""Manual test: Twilio trial voice call that speaks a custom message."""

import os
import sys
from html import escape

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
    os.environ["TWILIO_AUTH_TOKEN"],
)

message = "Hi Huda, how are you?"
if not message:
    sys.exit("hudhud not valid")

# Escape special characters so the message is safe to include in TwiML.
safe_message = escape(message)

twiml = f"""
<Response>
    <Say language="ar-XA" voice="Google.ar-XA-Standard-A">{safe_message}</Say>
</Response>
"""

try:
    call = client.calls.create(
        to=os.environ["TEST_PHONE_NUMBER"],
        from_=os.environ["TWILIO_FROM_NUMBER"],
        twiml=twiml,
    )

    print(f"Call requested. Status: {call.status}")
    print(f"Call SID: {call.sid}")

except TwilioRestException as error:
    sys.exit(f"Twilio error {error.code}: {error.msg}")