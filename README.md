# Live Guard AI

An AI-powered emergency detection and response system by **Team APEX** for **RoboCraft 2.0.0 – Phase 2**
(*Emergency and Crisis Management* track).

> **Disclaimer:** A student competition prototype. It is not a medical device and does not give medical diagnoses.

---

## The idea

A smartwatch reads the wearer's pulse (PPG) and wrist movement (3-axis accelerometer). Live Guard AI:

1. **Estimates the heart rate** from the raw signal with a machine-learning model, and checks the signal is clear enough to trust.
2. **Decides if the pulse is dangerous for what the wearer is doing.** 150 BPM while exercising is normal; 150 BPM while sitting still is not. It can also learn the wearer's own resting range.
3. **Asks the wearer first.** The watch shows a 30-second countdown: *I'm OK*, *I was exercising*, *wrong reading*, or *I need help*.
4. **If there is no answer or help is requested,** an agent tells the emergency contact (SMS / ntfy), finds the 5 nearest hospitals to the wearer's **live location** (OpenStreetMap), and **asks the contact to approve** which hospital to call.
5. **No hospital is ever called without a person's approval.** In this prototype the call is a dry run or goes to the team's test phone, never to a real hospital.

**Location.** Only the browser's live location is used; there is no fixed fallback position. Without it, the watch shows
*الموقع غير متاح*, no hospital is searched, and the contact is still told (with "location not available"). The map link is
sent to the contact only if the wearer ticks *أوافق على إرسال موقعي لجهة الاتصال عند الطوارئ* on the page.

An optional **local LLM** (runs on this computer only) writes the messages, reads the situation before the wearer is asked, and plans the agent's steps. The code sets the rules it must follow, and everything works without it.

## How it is built

| Part | Folder / files | What it does |
|---|---|---|
| Signal processing & ML | `data_processing/`, `models/` | Signal quality, features, heart-rate model (scikit-learn, trained on PPG-DaLiA) |
| Emergency detection | `ai_agent/detector.py`, `context.py`, `calibration.py` | Rest vs. exercise limits, how long it lasts, personal baseline |
| Agent & human approval | `ai_agent/agent.py`, `planner.py`, `approval.py`, `ntfy_approval.py` | Wearer check, contacts, hospital lookup, approval before any call |
| Local LLM (optional) | `ai_agent/llm.py` | Messages, reading the situation, planning, all inside code rules |
| Smartwatch simulator | `smartwatch_simulator/`, `ai_agent/simulator.py` | Watch page in the browser, connected to the Python backend |
| Tests | `tests/` | Unit tests (no internet or LLM needed) |

---

## How to run

You need **Python 3.13** (3.12 also works) **or** Docker Desktop, plus a browser. Internet is used only for the hospital map.

### Option A: Python (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ai_agent.simulator
```

macOS / Linux: use `python3 -m venv .venv` and `source .venv/bin/activate`.

When the terminal prints `Simulator: http://127.0.0.1:8765`, the server is running. Leave the terminal open and go to
**<http://127.0.0.1:8765>**. Allow location access when the browser asks (needed for the hospital search). Stop the
server with `Ctrl+C`.

- If PowerShell refuses `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` first.
- Open the page as `127.0.0.1` or `localhost`, not by the computer's IP address.
- **Windows "DLL load failed" from scipy** (Smart App Control): inside the venv, run `pip install scipy==1.16.3`.

### Option B: Docker

```bash
docker compose up --build
```

Then open <http://localhost:8765>. The local LLM is not available inside Docker.

### Optional: local LLM (Ollama)

1. Install [Ollama](https://ollama.com/download) and download the model (about 2 GB, once):
   ```bash
   ollama pull qwen2.5:3b
   ```
2. Add to `.env`:
   ```dotenv
   LLM_PROVIDER=openai
   LLM_API_KEY=ollama
   LLM_MODEL=qwen2.5:3b
   LLM_BASE_URL=http://127.0.0.1:11434/v1
   ```
3. Restart the simulator. It prints `Agent planner: local LLM ...`, and the bar under the watch says `local LLM enabled`.

For privacy, the app accepts only a local LLM (`127.0.0.1` / `localhost`), so health data never leaves the computer.

### Optional: settings (`.env`)

Without a `.env` everything works, and nothing is sent. To set it up, copy the template (`copy .env.example .env`) and fill in only what you need:

| Variable | Purpose |
|---|---|
| `CONTACTS`, `WEARER_NAME` | Emergency contacts as `Name:+962790000000,...` |
| `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, `TEST_PHONE_NUMBER` | Real SMS to the contact |
| `HOSPITAL_TEST_NUMBER` | After approval, a real call to the team phone that plays "the hospital" (without it: dry run) |
| `TWILIO_TRIAL_MODE` | `true` for a Twilio trial account (the call then plays Twilio's sample message) |
| `SIMULATOR_ENABLE_NTFY`, `NTFY_TOPIC` | Alerts and approval on the contact's phone through ntfy.sh (`true` gives a new random topic each start) |
| `COUNTDOWN_SECONDS`, `APPROVAL_SECONDS` | Time to answer (default 30 s) and to approve |
| `PATIENT_REST_MIN_BPM`, `PATIENT_REST_MAX_BPM` | Resting limits (default 40–120 BPM) |

Check the Twilio setup without sending anything: `python -m ai_agent.check_tools twilio` (every line should be `[ok]`).
A Twilio trial calls and texts only numbers verified in the Twilio console. Keep `.env` private and never commit it.

### Run the tests

```bash
python -m unittest discover -s tests -t .
```

The tests need neither internet nor Ollama, and send nothing. The run ends with `OK` (a few live-LLM tests are skipped).

---

## Demo for the judges (about 3 minutes)

1. Put `SIMULATOR_ENABLE_NTFY=true` in `.env`, start the simulator, open <http://127.0.0.1:8765> and allow location.
   A small box at the top of the page says **لاستلام إشعارات الطوارئ من الرابط التالي** with an ntfy link: open it
   on your phone (any browser, or the free ntfy app) before the next steps.
2. Press **وضع طبيعي (راحة)**. The watch shows a normal resting pulse.
3. Press **نبض مرتفع مستمر أثناء الراحة**. After about 30–40 s the watch asks the wearer, with a 30 s countdown.
4. Press **اطلب المساعدة الآن** (or let the countdown end).
5. Watch the agent panel: the goal, the plan, and each decision with who made it (LLM, fixed plan, or code rules).
6. On the phone: the **APPROVAL NEEDED** notification lists the 5 nearest hospitals and the wearer's location, with
   **✗ Do not call**. Under it, one notification per hospital with a **✓ Call hospital N** button. (Without ntfy,
   approve in the **contact phone** panel on the page.)
7. After **✓ Call**, the watch shows the call; press **العودة للمراقبة**. After **✗ Do not call** (or no answer), the watch
   shows why and goes back to monitoring by itself after 5 s.
8. Press **تمرين رياضي**. The pulse is just as high, but there is **no alert**, because the wearer is moving.
9. Optional: deny location in the browser and repeat steps 3–4. The watch shows **الموقع غير متاح**, no hospital
   is searched, and the contact is still told.

Press **إعادة ضبط** between cases. **جرّب حالتك** lets you type any pulse (30–220) and movement and run it through the whole system.

---

## Results

**Heart-rate model** (PPG-DaLiA, 15 people; each person tested on a model that never saw them):

| | Mean error | Within 10 BPM |
|---|---|---|
| Unseen people S1–S14 (average) | 8.9 BPM | 72% |
| Held-out person S15 | 5.4 BPM | 83% |

Full numbers: `models/metrics.json`.

**Detection scenarios** (`python experiments/scenario_eval.py`, 14 generated scenarios with the local LLM; expected results written before the first run):

- **6 of 7** danger scenarios detected. The one missed is a very slow pulse (< 50 BPM) read through the signal, a known limit.
- **0 false alarms** in the scenarios that should stay quiet (rest, walking, exercise, short spike, weak signal).

These are generated signals, not clinical data.

## Known limits

- The simulator sends generated signals, not data from a real watch.
- A pulse below about 50 BPM is not read from the signal.
- During heavy movement (walking, stairs) the signal is often unclear, so the watch shows "signal lost" rather than guess.
- Trained on 15 adults from one study. It has not been tested on other people, watches or medical conditions.
- A real hospital is never called.
- On a computer, the browser's location comes from Wi-Fi / IP and can be off by hundreds of metres or more.
- ntfy topics are public: anyone who knows the topic name can read it. Use a random topic for demos.

**Data:** PPG-DaLiA (Reiss et al., 2019), UCI ML Repository, doi:10.24432/C53890, CC BY 4.0. Only trained models and error numbers are in this repository. It holds no raw recordings or personal data.

---

**Developed by Team APEX** · *RoboCraft 2.0.0 – Phase 2 | Emergency & Crisis Management*
