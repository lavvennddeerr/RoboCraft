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
- Sends emergency SMS notifications to designated contacts.
- Looks up nearby hospitals.
- Requires explicit human approval before placing a hospital call.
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
│   ├── models.py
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
│   └── Unit test suite (144 tests)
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
| Twilio variables | Credentials and settings for SMS integration |

> Keep your `.env` file private. Never commit API credentials, tokens, or personal information to GitHub.

### 3. Run Tests

```bash
python -m unittest discover -s tests -t .
```

The project includes **144 unit tests**.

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

---

**Developed by Team APEX**  
*RoboCraft 2.0.0 – Phase 2 | Emergency & Crisis Management*