# Live Guard AI

An AI-powered emergency detection and response coordination system developed by **Team APEX** for **RoboCraft 2.0.0 – Phase 2**, under the *Emergency and Crisis Management* track.

Live Guard AI analyzes wrist-based PPG signals and 3-axis accelerometer data (`X`, `Y`, `Z`) to detect abnormal resting heart rates, taking each wearer's personalized baseline into account. It then coordinates emergency notifications and hospital calls through a human-approved response workflow.

> **Disclaimer:** This is a student competition prototype. It is not a clinically validated medical device and does not provide medical diagnoses.

---

## Architecture

The system consists of four main components:

### 1. Signal Processing & Machine Learning
**Directories:** `data_processing/`, `shared/`, `models/`

- Validates 8-second `SensorWindow` inputs.
- Extracts PPG and motion-related features.
- Assesses signal quality and resting-state conditions.
- Estimates heart rate (BPM) using a trained `scikit-learn` model.

### 2. Emergency Detection
**File:** `ai_agent/detector.py`

- Evaluates sensor windows over time.
- Manages detection states: `normal`, `watching`, `remeasure`, `signal_lost`, `alert`, and `alert_open`.
- Supports personalized resting heart-rate ranges and persistence settings through `PatientProfile`.

### 3. Emergency Agent & Human Approval
**Files:** `ai_agent/agent.py`, `ai_agent/approval.py`, `ai_agent/interaction.py`

- Coordinates the emergency response workflow.
- Starts a countdown for the wearer to dismiss a false alarm.
- Tells the emergency contact by SMS and voice call (Twilio) with an ntfy backup, or dry-run when nothing is configured; the contact chooses and approves the hospital from their phone.
- Looks up nearby hospitals.
- Requires explicit human approval before the hospital-call tool is invoked.
- Records case audits in JSONL format.

### 4. Tools & Evaluation
**Files:** `ai_agent/tools.py`, `ai_agent/check_tools.py`, `ai_agent/demo.py`, `ai_agent/evaluate_detector.py`

- Integrates OpenStreetMap for hospital lookup.
- Supports Twilio SMS and dry-run notification modes.
- Provides dry-run hospital call scripts.
- Includes scenario demonstrations and PPG-DaLiA evaluation tools.

---

## Project Structure

```text
Live-Guard-AI/
│
├── ai_agent/
│   ├── agent.py
│   ├── approval.py
│   ├── check_tools.py
│   ├── demo.py
│   ├── detector.py
│   ├── evaluate_detector.py
│   ├── interaction.py
│   ├── llm.py
│   ├── live_tools.py
│   ├── models.py
│   ├── simulator.py
│   ├── settings.py
│   └── tools.py
│
├── data_processing/
│   ├── features.py
│   ├── hr_estimator.py
│   ├── preprocessing.py
│   ├── replay.py
│   ├── signal_quality.py
│   ├── synthetic.py
│   └── train_hr_model.py
│
├── shared/
│   └── sensor_window.py
│
├── models/
│   ├── hr_model.joblib
│   └── metrics.json
│
├── tests/
│   └── Unit test suite
│
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .dockerignore
├── requirements.txt
└── README.md
```

---

## Setup & Run

### Quick start (for the jury or any new computer)

The project runs the same way on Windows, macOS and Linux. Pick **one** option.

#### Option A: Docker (recommended, nothing else to install)

Needs only [Docker Desktop](https://www.docker.com/products/docker-desktop/), running.

```bash
docker compose up --build
```

Open <http://localhost:8765> and allow location access when the browser asks.
Stop with `Ctrl+C`. The first build takes a few minutes; later starts are fast.

No `.env` file is needed: without one, the defaults are used and nothing is sent anywhere.
The page is published only on this computer (`127.0.0.1`), not to the network.

Without Docker Compose:

```bash
docker build -t live-guard-ai .
docker run --rm -p 127.0.0.1:8765:8765 live-guard-ai
```

Run the tests or the console demo in the container:

```bash
docker run --rm live-guard-ai python -m unittest discover -s tests -t .
docker run --rm -it live-guard-ai python -m ai_agent.demo --offline
```

#### Option B: Python virtual environment

Needs **Python 3.13** (3.12 also works).

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ai_agent.simulator
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ai_agent.simulator
```

Then open <http://127.0.0.1:8765>. If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope Process Bypass` first.

> Open the page as `localhost` or `127.0.0.1`, not by the computer's IP address: browsers only
> share GPS with secure or local pages, and the server refuses other addresses.

### Configure (optional)

Copy the template and fill in only what you need:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

Every setting is optional. [.env.example](.env.example) holds the Twilio and ntfy keys; any of
the settings below can be added to `.env` the same way (`NAME=value`):

| Variable | Description |
|---|---|
| `WEARER_NAME`, `CONTACTS` | Wearer's name; emergency contacts as `Name:+962790000000,...` |
| `LOCATION_LAT`, `LOCATION_LON` | Fallback location when the browser shares no GPS (default: Irbid) |
| `COUNTDOWN_SECONDS`, `APPROVAL_SECONDS` | Time to answer the check-in (default 30) and to approve the call (default 60) |
| `PATIENT_REST_MIN_BPM`, `PATIENT_REST_MAX_BPM`, `PATIENT_PERSIST_SECONDS` | Resting heart-rate limits (default 40–120 BPM, 30 s) |
| `SIMULATOR_ENABLE_NTFY`, `NTFY_TOPIC` | Opt in to public ntfy.sh test notifications |
| `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`, `LLM_TIMEOUT_SECONDS` | Optional **local** model (loopback only) |
| `TWILIO_*`, `TEST_PHONE_NUMBER`, `HOSPITAL_TEST_NUMBER` | SMS and call to the emergency contact; real call to the team phone that plays the hospital (see Twilio setup) |

> Keep your `.env` file private. Never commit API credentials, tokens, or personal information.
> Docker never copies `.env` into the image; Compose passes it in at run time if it exists.

### Run Tests

```bash
python -m unittest discover -s tests -t .
```

The project includes **222 unit tests**.

### Run Demonstrations

```bash
python -m ai_agent.demo             # six scripted cases (real map, ntfy notification)
python -m ai_agent.demo --offline   # no internet: fake sample hospitals, nothing is sent
python -m ai_agent.demo --console   # you answer the countdown and approve yourself
```

---

## Key Features

- **Motion-Aware Heart Rate Estimation:** Uses PPG and 3-axis accelerometer data to identify motion-related noise and distinguish activity-related heart rate elevation from abnormal resting readings.
- **Signal Quality Assessment:** Evaluates signal reliability before using measurements for emergency detection.
- **Personalized Patient Baseline:** Uses `PatientProfile` to customize resting heart-rate limits and detection persistence for each wearer.
- **Time-Based Emergency Detection:** Evaluates readings over time to reduce false alarms and identify potential emergencies.
- **Human-in-the-Loop Approval:** Requires explicit human approval and a valid `ApprovalToken` before placing a hospital call.
- **Emergency Response Coordination:** Supports wearer countdowns, contact notifications, hospital lookup, and approved emergency calls.
- **Audit Logging:** Records emergency case events for traceability.
- **Cross-Machine Docker Execution:** Provides a reproducible environment for running tests and demos across different machines.

## Connected Smartwatch Simulator

The browser simulator can send generated 8-second PPG and accelerometer windows to the Python
estimator and `EmergencyDetector`. The backend reports the resulting states back to the page;
the browser no longer creates emergency alerts or hospital results by itself.

Start the local bridge from the repository root (or use `docker compose up`, see Quick start):

```bash
python -m ai_agent.simulator
```

Open <http://127.0.0.1:8765> in a browser that supports geolocation. On startup, the page asks
for location permission; the watch shows **Live GPS** when granted and **Fallback / Simulated**
when location is denied, unavailable, or the page is not in a secure context. The backend's
configured `LOCATION_LAT` / `LOCATION_LON` are used for fallback. Each sensor window sends the
current location to the local backend, which uses it for hospital lookup and briefings.

Choose **Normal** or **Patient calibration**. In patient mode,
start the normal 74 BPM scenario and let calibration converge before trying the high-rate case.
The high-resting-heart-rate case must persist through the detector's configured time before the
wearer countdown starts. The buttons in the countdown send a real response to the Python agent.
If the wearer does not answer within the countdown, the agent finds nearby hospitals on
OpenStreetMap and tells the **emergency contact** (not the wearer). The contact then chooses
which hospital to call, or refuses, and only then does the dry-run call step run.

How the emergency contact is reached (all free, no new sign-up):

| `.env` has | Contact is told by | Contact approves the call |
|---|---|---|
| Twilio keys + `TEST_PHONE_NUMBER` (or `CONTACTS`) | SMS; with `TWILIO_VOICE_ALERTS=true` (paid account) also a voice call that reads the alert aloud; ntfy only if these fail | ntfy notifications on their phone: one per hospital (up to 5) with a **Call** button, plus **Do not call** |
| `NTFY_TOPIC` only | ntfy | ntfy notifications, as above |
| nothing | dry run, nothing is sent | the **contact phone** panel next to the watch in the browser |

SMS and voice calls reach any phone, with no app installed. The SMS links to the ntfy page,
where the contact chooses the hospital in any web browser; the free ntfy app (no account) is only
needed to get ntfy push notifications. The watch itself never asks the wearer to approve a hospital call. If the
phone request cannot be sent, the browser panel takes over. Without `APPROVAL_SECONDS` in `.env`,
the contact gets 120 s to answer on the phone.

After approval, if `HOSPITAL_TEST_NUMBER` is set, the agent places a **real call to the team's
own phone, which plays the hospital**, and reads the briefing aloud. A real hospital is never
called. Without `HOSPITAL_TEST_NUMBER` the call stays a dry run.

#### Twilio setup

1. **Trial account (SMS only):** in the Twilio console, get the free trial phone number and verify
   the emergency contact's number under **Phone Numbers > Verified Caller IDs**. Trial messages
   start with a Twilio notice. **Paid account:** buy a number with **SMS** and **Voice**, and set
   `TWILIO_VOICE_ALERTS=true` to also call the emergency contact.
2. Allow the destination countries (for example Jordan) in **Messaging > Settings > Geo
   permissions** and in **Voice > Settings > Geo permissions**.
3. Copy `.env.example` to `.env` and fill in `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`,
   `TWILIO_FROM_NUMBER`, `TEST_PHONE_NUMBER` (the emergency contact) and optionally
   `HOSPITAL_TEST_NUMBER` and `NTFY_TOPIC`.
4. Check everything without sending anything:

   ```bash
   python -m ai_agent.check_tools twilio
   ```

   Every line should say `[ok]`. Until then, a failed SMS and call fall back to ntfy.

Each alert costs one SMS per contact (and one call per contact with voice alerts on), plus one call to the hospital stand-in after
approval. Messages use plain characters only, so an SMS is not split into extra paid parts.

Safety and current prototype limits:

- The simulator sends generated test signals, not data from a physical smartwatch.
- Hospital lookup uses real OpenStreetMap data. Without a `.env` nothing is sent. A real
  hospital is never called: the approved call goes to the team's test phone or is a dry run.
- ntfy topics are public to anyone who knows the URL. The location (which may be real browser
  GPS) is therefore sent only by SMS; the ntfy copies have coordinates and map links removed.
  `SIMULATOR_ENABLE_NTFY=true` turns ntfy on with a random topic printed by the server.
- Live browser coordinates are sent to the local bridge and to OpenStreetMap for hospital
  discovery. If location permission is unavailable, the configured simulated coordinates are used.
- Optional LLM assistance can tailor the wearer check-in, classify free-text responses, and compose
  contact/approval/call briefings. It is not part of the safety-critical detector or baseline
  learner. Without a configured key, or if the local service fails, deterministic safeguards and
  templates remain active.
- For privacy, LLM requests are restricted to loopback endpoints (`localhost`, `127.0.0.1`, or
  `::1`); public OpenAI/Gemini endpoints are deliberately rejected so heart-rate data, precise
  location, and wearer text are not sent to third parties. Example local OpenAI-compatible settings:

  ```dotenv
  LLM_PROVIDER=openai
  LLM_API_KEY=your-local-server-token
  LLM_MODEL=your-local-model
  LLM_BASE_URL=http://127.0.0.1:8000/v1
  LLM_TIMEOUT_SECONDS=4
  ```

- The accelerometer decides which limits apply. At rest: the resting range (40–120 BPM, or the
  patient's). While moving: the exercise limits (50–180 BPM). For 3 minutes after exercise that
  lasted at least 45 s, the exercise limits still apply while the pulse comes down; a short jolt
  of the arm does not count. Either way the pulse must stay outside the limits for 30 s.
- In patient mode the detector keeps running with the default limits while calibrating. Only
  clear resting windows that those limits call normal are learned (not during or just after
  exercise), and a resting rate outside 40–120 BPM is never learned: such readings are skipped.
  A wearer whose real resting range is outside it needs `PATIENT_REST_*` set by a person.
  Dismissing an alert or closing a case keeps the calibrated profile; only **Reset** returns to
  normal mode.
- After "I'm OK" the detector stays quiet for 10 minutes, unless the pulse goes 20 BPM further
  out of range than it was then. A case where help was requested ends without this quiet time.
- `PATIENT_REST_MIN_BPM`, `PATIENT_REST_MAX_BPM` and `PATIENT_PERSIST_SECONDS` also set the
  simulator's normal-mode limits. Blank values in `.env` mean "use the default".
- The bridge only accepts requests addressed to `127.0.0.1`/`localhost` from its own page, with
  JSON bodies, so other websites open in the browser cannot approve or dismiss alerts.
- The bridge binds to `127.0.0.1` and is a local demonstration server, not a production or
  internet-facing service. Calibrated profiles are held in memory only. The heart-rate estimator
  is a scikit-learn model, and the simulator still uses generated signals rather than a physical
  watch.

This is not a medical device. Do not use it to monitor or respond to a real emergency.

---

**Developed by Team APEX**  
*RoboCraft 2.0.0 – Phase 2 | Emergency & Crisis Management*
