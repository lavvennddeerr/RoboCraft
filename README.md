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
- Supports dry-run notifications by default, with optional ntfy/Twilio integrations.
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
├── .dockerignore
├── requirements.txt
└── README.md
```

---

## Setup & Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create an optional `.env` file in the project root to customize the system.

Available settings include:

| Variable | Description |
|---|---|
| `WEARER_NAME` | Wearer's name |
| `CONTACTS` | Emergency contacts |
| `LOCATION_LAT` | Wearer's latitude |
| `LOCATION_LON` | Wearer's longitude |
| `PATIENT_REST_MIN_BPM` | Minimum personalized resting heart rate |
| `PATIENT_REST_MAX_BPM` | Maximum personalized resting heart rate |
| `PATIENT_PERSIST_SECONDS` | Required persistence duration |
| `SIMULATOR_ENABLE_NTFY` | Set to `true` to opt in to public ntfy test notifications from the connected simulator |
| `NTFY_TOPIC` | Optional ntfy topic; public to anyone who knows its URL |
| `LLM_PROVIDER` | Optional local endpoint format: `openai` or `gemini` |
| `LLM_API_KEY` | Key/token for your local model server; without it, deterministic wording/classification is used |
| `LLM_MODEL` | Model name exposed by the local server |
| `LLM_BASE_URL` | Loopback base URL, e.g. `http://127.0.0.1:8000/v1` (OpenAI-compatible) |
| `LLM_TIMEOUT_SECONDS` | Local model request timeout, from 0.1 to 10 seconds (default: 4) |
| Twilio variables | Credentials and settings for SMS integration |

> Keep your `.env` file private. Never commit API credentials, tokens, or personal information to GitHub.

### 3. Run Tests

```bash
python -m unittest discover -s tests -t .
```

The project includes **195 unit tests**.

### 4. Run Demonstrations

Run the standard demo:

```bash
python -m ai_agent.demo
```

Run the interactive console demo:

```bash
python -m ai_agent.demo --console
```

### 5. Run with Docker

Build the Docker image:

```bash
docker build -t live-guard-ai .
```

Run the test suite inside the container:

```bash
docker run --rm live-guard-ai
```

Run the demo inside the container:

```bash
docker run --rm live-guard-ai python -m ai_agent.demo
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

Start the local bridge from the repository root:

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
After the countdown, the backend queries OpenStreetMap for nearby hospitals; the browser then
requires a human to approve a specific hospital before the dry-run call step runs.

Safety and current prototype limits:

- The simulator sends generated test signals, not data from a physical smartwatch.
- Hospital lookup uses real OpenStreetMap data. Notifications are dry-run by default; no SMS is
  sent. The final hospital call is always a dry run and never calls a hospital.
- To opt in to a real **test notification** through ntfy.sh, set
  `SIMULATOR_ENABLE_NTFY=true` in your local environment before starting the server. An optional
  `NTFY_TOPIC` selects the topic; otherwise a random one is created and printed by the server.
  ntfy topics are public to anyone who knows the URL. Use only synthetic/test data and do not put
  names, phone numbers, or real medical details in them.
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

- In patient mode, readings outside the calibration range (35–165 BPM) are skipped rather than
  learned. Dismissing an alert or closing a case keeps the calibrated profile; only **Reset**
  returns to normal mode. After a dismissal the detector stays quiet for its cool-down period.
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
### Run the Connected Simulator (using `.venv`)

```bash
# Activate your virtual environment first (.venv), then run:
python -m ai_agent.simulator
```

---

**Developed by Team APEX**  
*RoboCraft 2.0.0 – Phase 2 | Emergency & Crisis Management*