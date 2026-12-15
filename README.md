# Live Guard AI

An AI-powered emergency detection and response coordination system developed by **Team APEX** for **RoboCraft 2.0.0 – Phase 2**, under the *Emergency and Crisis Management* track.

Live Guard AI analyzes wrist-based PPG signals and 3-axis accelerometer data (`X`, `Y`, `Z`) to detect a heart rate that stays outside the safe range for the current activity (rest or
exercise), taking each wearer's personalized resting baseline into account. It then coordinates emergency notifications and hospital calls through a human-approved response workflow.

> **Disclaimer:** This is a student competition prototype. It is not a clinically validated medical device and does not provide medical diagnoses.

---

## Architecture

The system consists of four main components:

### 1. Signal Processing & Machine Learning
**Directories:** `data_processing/`, `shared/`, `models/`

- Validates 8-second `SensorWindow` inputs.
- Extracts PPG and motion-related features.
- Assesses signal quality and resting-state conditions.
- Estimates heart rate (BPM) using a trained `scikit-learn` model. The model only outputs about
  53–170 BPM, so a separate peak check (`data_processing/peak_check.py`) reads clear pulses above
  165 BPM straight from the PPG. Slow pulses below about 50 BPM are not read (see
  [What the watch reads](#what-the-watch-reads-30220-bpm)).
- Learns, per person, the pulse expected from their wrist movement now and over the last minutes
  (`data_processing/personal_pulse.py`, trained on the public PPG-DaLiA recordings; see
  [Personal expected pulse](#personal-expected-pulse-person-selector)).

### 2. Emergency Detection
**File:** `ai_agent/detector.py`

- Evaluates sensor windows over time.
- Manages detection states: `normal`, `watching`, `remeasure`, `signal_lost`, `alert`, `alert_open`, and `snoozed`.
- Uses the accelerometer to pick rest or exercise limits (see the safety notes below).
- Computes facts about the situation (`ai_agent/context.py`): still, light movement, exercise or
  recovery; whether the pulse comes down after exercise; how fast it rises at rest; doubt about
  the signal; episodes in the last hour. With the local LLM, the model reads them together just
  before the wearer would be checked (see Reading the situation below).
- Bothers the wearer as little as possible. Exercise, or recovery after it, within the limits:
  nothing is asked, it is only logged. A pulse a little above the resting limit (less than
  20 BPM over, with no forced rule): watched silently for up to 2 minutes (`MILD_WATCH_SECONDS`);
  back in range means the wearer is never asked; still high at the end means one question. The
  forced cases are asked once after 30 s, as before.
- Slow windows (a browser tab in the background sends about one a minute): an abnormal reading
  right after another one, with no reading in between, continues the same stretch for up to 90 s
  (`slow_window_seconds`). A pulse that stays high is still asked about and counts as one
  episode; before, each slow window counted as a new episode and the wearer was never asked.
- Supports personalized resting heart-rate ranges and persistence settings through `PatientProfile`,
  learned automatically in patient mode (`ai_agent/calibration.py`).
- With a person selected (S1–S15, `ai_agent/personal.py`): the gap between the actual pulse and the
  pulse that person's learned model expects goes to the alert logic and the LLM judge. **Default**
  behaves exactly as without it. The fixed limits and the forced cases stay the same for everyone.

### 3. Emergency Agent & Human Approval
**Files:** `ai_agent/agent.py`, `ai_agent/planner.py`, `ai_agent/approval.py`, `ai_agent/interaction.py`, `ai_agent/ntfy_approval.py`

- Coordinates the emergency response workflow.
- With a local LLM (optional, see below), the model proposes a plan and picks each next step from
  the actions the code allows at that moment. The code decides what is allowed: the wearer is asked
  first, and no call is made without a person's approval. Without an LLM, or if its answer is
  invalid, the fixed plan is used. The watch page shows the goal, the plan and every decision with
  who made it: **LLM**, **الخطة الثابتة** (fixed plan) or **قواعد الكود** (code rules: only one
  action was allowed).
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
│   ├── calibration.py
│   ├── check_tools.py
│   ├── context.py
│   ├── demo.py
│   ├── detector.py
│   ├── evaluate_detector.py
│   ├── interaction.py
│   ├── llm.py
│   ├── live_tools.py
│   ├── models.py
│   ├── ntfy_approval.py
│   ├── personal.py
│   ├── planner.py
│   ├── simulator.py
│   ├── settings.py
│   └── tools.py
│
├── data_processing/
│   ├── features.py
│   ├── hr_estimator.py
│   ├── personal_pulse.py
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
│   ├── metrics.json
│   ├── personal_pulse.joblib
│   └── personal_metrics.json
│
├── smartwatch_simulator/
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── experiments/
│   └── Manual one-off scripts (not needed to run the project)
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

### Requirements

- **Python 3.13** (3.12 also works), or Docker Desktop instead of Python.
- The packages in [requirements.txt](requirements.txt), installed by `pip` below: `numpy`,
  `scipy`, `scikit-learn`, `joblib`, `python-dotenv`, `twilio`. The trained heart-rate model
  (`models/hr_model.joblib`) and the per-person expected-pulse models
  (`models/personal_pulse.joblib`) are in the repository; nothing has to be trained or downloaded.
- A browser (Chrome, Edge or Firefox) and an internet connection for the hospital map
  (OpenStreetMap). Without internet the agent still runs and reports that no hospital was found.
- **Optional:** [Ollama](https://ollama.com) with the `qwen2.5:3b` model (about 2 GB on disk) for the
  local LLM. Everything works without it; see [Optional: local LLM](#optional-local-llm-ollama--qwen253b).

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

The local LLM is not available in Docker: the LLM must be on `127.0.0.1`, and inside the container
that is the container itself. Docker runs with the fixed plan and the built-in rules; use Option B
for the LLM.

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

The server is ready when it prints `Simulator: http://127.0.0.1:8765` and the planner it uses
(`Agent planner: local LLM ...` or `Agent planner: fixed plan`). Stop it with `Ctrl+C`.

#### If Windows blocks scipy

On Windows 11 with **Smart App Control** on, starting the simulator or the tests can fail with
`ImportError: DLL load failed ... An Application Control policy has blocked this file`, from
`scipy`. Do not turn Smart App Control off. Instead, install an older scipy whose files Windows accepts, in the virtual environment only:

```powershell
pip install scipy==1.16.3
python -c "import scipy.signal, sklearn; print('ok')"
```

`scipy 1.16.3` works with the pinned `numpy` and `scikit-learn` and all tests pass with it. Do not
run `pip install -r requirements.txt` again afterwards: it would put back the blocked version.
If it is still blocked, use Docker (Option A), which is not affected.

### Optional: local LLM (Ollama + qwen2.5:3b)

The LLM writes the briefings, reads the wearer's typed reply, reads the
situation just before the wearer is checked, and plans the agent's steps within the code's rules. It runs only on this computer: the app refuses any LLM
address that is not `127.0.0.1`/`localhost`, so health data and location never leave it.

1. Install Ollama from <https://ollama.com/download> (Windows and macOS installer; Linux:
   `curl -fsSL https://ollama.com/install.sh | sh`). It runs in the background on port 11434.
2. Download the model (about 2 GB, once):

   ```bash
   ollama pull qwen2.5:3b
   ```

3. Keep the model loaded, so the first alert does not wait for it to load (10 s or more).
   Windows: `setx OLLAMA_KEEP_ALIVE -1`, then quit Ollama from the tray and start it again.
   macOS/Linux: set `OLLAMA_KEEP_ALIVE=-1` in Ollama's environment.
4. Add to `.env` (create it as shown under Configure):

   ```dotenv
   LLM_PROVIDER=openai
   LLM_API_KEY=ollama
   LLM_MODEL=qwen2.5:3b
   LLM_BASE_URL=http://127.0.0.1:11434/v1
   LLM_TIMEOUT_SECONDS=8
   ```

   `LLM_API_KEY` must not be empty, but Ollama ignores its value.
5. Restart the simulator. It prints `Agent planner: local LLM ...`, and the bar under the watch says
   `local LLM enabled`. To keep the LLM for text but use the fixed plan, add `AGENT_PLANNER=fixed`.

A graphics card is optional: `qwen2.5:3b` answers in about half a second on a 6 GB GPU and usually in a
few seconds on a CPU with 8 GB of RAM. If the model is slow, stopped or missing, every step falls back to
the fixed plan and built-in rules, and the page shows the reason (for example
`local LLM unavailable (TimeoutError)`).

Each job has its own status (reply, briefing, planner, context judge; the wearer's question is
fixed text, see Wearer replies below). If the model answers
but one job's answer is rejected, only that job uses its template, and the bar says, for example,
`local LLM enabled (template used for: briefing)`.

**How the model's wording is kept safe.** The briefing gets the alert as words only
(for example "above the safe range", "rising"), never numbers, coordinates or names. The model may
write a placeholder (`{pulse}`, `{range}`, `{duration}`) and code puts the checked value in. Code
rejects a sentence with digits, too long, with a forbidden medical term, an unknown placeholder,
advice or urgency words (doctor, urgent, emergency, patient, …), or that puts the pulse on the wrong
side of the range. A rejected sentence is sent back once with the reason; if the second answer also
fails, the template is used. Measured on 8 varied alerts with `qwen2.5:3b` (when the model still
wrote the wearer's question): check-in 0/8 and briefing 1/8 still use the template (before this change: 6/8 and 7/8, mostly for echoing numbers). Passing the
checks does not prove a sentence is perfect: one check-in called a falling pulse "stable".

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
| `MILD_WATCH_SECONDS` | How long a pulse a little above the resting limit is watched silently before the wearer is asked (default 120, 0 to 600; 0 turns the silent watch off and asks at 30 s) |
| `SIMULATOR_ENABLE_NTFY`, `NTFY_TOPIC` | Opt in to public ntfy.sh test notifications |
| `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`, `LLM_TIMEOUT_SECONDS` | Optional **local** model (loopback only, timeout up to 10 s); see Optional: local LLM |
| `AGENT_PLANNER` | `fixed` to use the fixed plan even when the LLM is configured |
| `CONTEXT_JUDGE` | `off` to keep the LLM out of reading the situation (no early question during the silent watch; otherwise check at 30 s) |
| `TWILIO_*` (including `TWILIO_VOICE_ALERTS` and `TWILIO_TRIAL_MODE`), `TEST_PHONE_NUMBER`, `HOSPITAL_TEST_NUMBER` | SMS and call to the emergency contact; real call to the team phone that plays the hospital (see Twilio setup) |

> Keep your `.env` file private. Never commit API credentials, tokens, or personal information.
> Docker never copies `.env` into the image; Compose passes it in at run time if it exists.

### Run Tests

```bash
python -m unittest discover -s tests -t .
```

The project includes **459 unit tests**; the run ends with `OK (skipped=6)`. They need neither
internet nor Ollama, and they send nothing. The 6 skipped tests check typed replies, the
situation reading and the model's wording against the real local model; with Ollama running and the LLM settings in
`.env`, run them with:

```bash
LLM_LIVE_TEST=1 python -m unittest tests.test_llm_live -v
```

In Windows PowerShell, run `$env:LLM_LIVE_TEST="1"` first, then the command without the
`LLM_LIVE_TEST=1 ` prefix.

### Run Demonstrations

```bash
python -m ai_agent.demo             # six scripted cases (real map, ntfy notification)
python -m ai_agent.demo --offline   # no internet: fake sample hospitals, nothing is sent
python -m ai_agent.demo --console   # you answer the countdown and approve yourself
```

### Ready test inputs

Everything below works with no `.env`. Nothing is sent, and the hospital call is a dry run.

**Sensor scenarios** (buttons to the side of the watch; the browser generates 8-second PPG and
motion windows every 2 s and the Python model estimates the heart rate from them):

| Button | What it generates | Expected result |
|---|---|---|
| وضع طبيعي (راحة) | Resting heart rate 58–80 BPM, no movement | Normal |
| تمرين رياضي (نبض مرتفع + حركة) | Resting rate + 55–95 BPM, arm movement 0.35–0.8 g | No alert: exercise limits 50–180 BPM |
| نبض مرتفع مستمر أثناء الراحة | 145–172 BPM, no movement (25 or more over the limit: a forced case) | Alert after about 30–40 s, then one 30 s question on the watch |
| محاكاة نبض خطر (on the watch) or the side (SOS) button | Same as the row above | Same as the row above |
| إعادة ضبط | Back to normal mode and resting data | |

**Your own case** (**جرّب حالتك**, under the scenario buttons). Type a pulse (**النبض**), choose
the movement (**الحركة**: still, light movement, walking or exercise) and press **ابدأ**. Any pulse from 30 to 220 is accepted. From 50 BPM still (or with light
movement) and from 100 BPM with walking or exercise, the number goes through the signal reading
(PPG wave and model), as before. Below that, it is sent as a **direct reading** (see
[Direct reading](#direct-reading-of-a-low-typed-pulse)); the page and the watch then show
**قراءة مباشرة: لم تُقرأ من موجة الإشارة**. The page generates windows with that pulse and movement every 2 s. They go
through the same detector, local model and agent as every other case, and continue until
another button is pressed. Examples: `130` still → watched silently, then one question after
about 2 minutes; `150` with exercise → nothing is asked (exercise limits 50–180 BPM).

**Reading the situation** (the nine buttons under سيناريوهات قراءة الحالة). The panel **🔎 قراءة
الحالة**, at the bottom of the page under **تفاصيل القرار** (closed by default; click to open), shows the facts the code computes now and, when an episode reaches the
check, what decided it: the LLM, the code rules (قواعد الكود), or the safe fallback (بديل آمن).
Under **سُجّل فقط، ولم يُسأل مرتديها** it lists the last times the wearer was deliberately not asked.
Times are from the moment the pulse goes outside the limits. Measured with `qwen2.5:3b`, 3 runs of
each, on generated signals:

| Button | What it generates | Expected result |
|---|---|---|
| حركة خفيفة ونبض فوق الحد قليلاً | 127–133 BPM, light arm movement (under the 0.10 g "moving" line) | Silent watch: asked once at 120 s (3 of 3 runs). Same without the LLM |
| حركة خفيفة ونبض يعود وحده (عرض) | The same light movement and 127–133 BPM for 40 s, then the pulse settles back near rest (still light movement). Over the limit for about 34–40 s | The pulse is back during the silent watch: the wearer is never asked and no contact is told (3 of 3 runs; also without the LLM, and also if the model says "check now", because nothing shows it getting worse). The log shows "back in range during the silent watch" |
| تمرين ثم تعافٍ طبيعي | 1 min of hard exercise, then rest | No check; the panel shows the pulse coming down as expected |
| تمرين ثم نبض لا ينخفض | 1 min of hard exercise, then the pulse stays at about 145–150 at rest | Code rule "not coming down after exercise": check 1 min after exercise stops, plus 30 s |
| نبض يرتفع بسرعة أثناء السكون | Still; from about 100 BPM rising 18–25 BPM per minute | Code rule "rising fast at rest": check at 30 s, never watched quietly |
| نبض أعلى من المتوقع لهذا الشخص (داخل الحدود) | Still; 102–110 BPM, inside the 40–120 limits | Default: never asked (as before). With a person selected: if it is 20 BPM or more above what their model expects (their own limit: see the table below), silent watch and one question at 120 s; for S5 and S6, whose expected resting pulse is about 96 and 82, it is normal: never asked. Measured without the LLM on generated signals, one run per person: asked at 140 s (120 s of watch) for the 13 other people |
| نبض فوق الحد قليلاً ويزداد ببطء | Still; from about 122 BPM rising 6–8 BPM per minute (below the forced 10), up to 137 | Getting worse: the LLM says "check now" and code confirms (still rising 5 BPM per minute or more, or 8 BPM higher than at the start), so the wearer is asked early: at 58–80 s (3 of 3 runs). Without the LLM: at 120 s |
| الساعة مرتخية (شك في الإشارة) | 127–133 BPM, still; the pulse is lost for 6–8 s now and then | Signal doubt shown; silent watch, asked once at 120 s (3 of 3 runs) |
| نوبات متكررة | Three short spikes over the limit (14 s each), then it stays over | Episode count rises; on the 4th episode, code rule "4 episodes in the last hour": check at 30 s |

**Wearer replies** during the check-in. The watch asks one fixed question: "Abnormal heart rate.
Alerting your contact unless you tap I'm OK." The buttons act directly. A typed reply dismisses the
alert only if it plainly says the wearer is fine (for example `أنا بخير`, `انا منيح`, `I'm fine`,
`All good`) and has nothing else that could be a symptom, a negation, a doubt, a question or a
request. It may add exercise or a wrong reading (`صعدت الدرج للتو`, `the watch was loose`). This
strict rule is the same with or without the local LLM, and the model's answer can never dismiss an
alert. Every other typed reply asks for help.

| Reply | Result |
|---|---|
| Button أنا بخير (I'm OK), إلغاء: كنت أتمرن or إلغاء: قراءة خاطئة | Dismissed; quiet for 10 minutes |
| Button اطلب المساعدة الآن, or no answer before the countdown ends | Help requested |
| Typed: `أنا بخير، صعدت الدرج للتو` / `I'm fine, I just climbed the stairs` | Dismissed (clear reply rule) |
| Typed: `أنا تمام، قراءة خاطئة` / `I am okay, the watch was loose` | Dismissed (clear reply rule) |
| Typed: `أشعر بدوار وضيق نفس` / `chest pain` | Help requested (symptom safety rule) |
| Typed: `أنا بخير بس قلبي يدق بسرعة` / `I'm fine but my heart is racing` | Help requested |
| Typed: `يمكن أنا بخير` / `I think I'm fine`, `أنا بخير؟` / `I'm fine?` | Help requested |
| Typed: `أنا بخير، اتصلوا بأمي` / `I'm fine, call my mom` | Help requested |
| Typed: `مش بخير` / `I'm not fine`, `لا أعرف` | Help requested |
| Typed: `كنت أتمرن` / `I was exercising` (no "I'm fine") | Help requested: use the cancel button |

The old **jury panel** (لوحة التحكيم), which only classified a typed number, is hidden. Use
**جرّب حالتك** instead: it runs the whole path (signal, detector, model, agent).

**Console demo without a browser:** `python -m ai_agent.demo --offline` (sample hospitals, nothing sent).

### Suggested first case for a judge (about 3 minutes)

1. Start the simulator and open <http://127.0.0.1:8765>. Allow or deny location; both work.
2. Choose **عادي (40–120 BPM)** and press **وضع طبيعي (راحة)**. After a few seconds the watch
   shows a resting heart rate.
3. Press **نبض مرتفع مستمر أثناء الراحة**. The heart rate rises, and after about 30–40 s the watch
   asks once: "Abnormal heart rate. Alerting your contact unless you tap I'm OK.", with a 30 s
   countdown.
4. Type `أشعر بدوار وضيق نفس` and press **إرسال الرد** (or press **اطلب المساعدة الآن**).
5. Watch the agent panel next to the watch fill in: the goal, the proposed plan, and each decision
   with who made it and why.
6. Without `.env`, approve in the **contact phone** panel: choose a hospital to call, or refuse.
   With ntfy or Twilio set up, the approval arrives on the contact's phone instead. The call is a
   dry run; a real hospital is never called.
7. Press **إغلاق الحالة**. Then press **تمرين رياضي** for a minute: the heart rate is just as high,
   but no alert, because the wearer is moving; it is only logged under سُجّل فقط.
8. Press **حركة خفيفة ونبض يعود وحده (عرض)**: the pulse goes a little over the limit and settles
   back during the silent watch, so the wearer is never asked.

Run the exercise case after the alert case, or press **إعادة ضبط** in between: right after exercise
the exercise limits still apply, so a high resting rate is checked only once it is clear that the
pulse is not coming down (about 1.5 minutes after exercise stops).

---

## Personal expected pulse (Person selector)

The selector **الشخص** under the mode buttons picks **Default** or one of 15 people, S1–S15. Each is
an anonymised subject of the public PPG-DaLiA dataset; we use no personal data of our own. For the
selected person, the page shows one short line: `النبض الآن: X | المتوقع له: Y | status`. The
status is طبيعي ✅ within the person's close-to-expected margin, أعلى بقليل above it, أعلى بكثير ⚠️
from the large-gap value, and أقل من المتوقع below the margin. The margins and the model's
error are under **تفاصيل القرار**. The simulator's **وضع طبيعي (راحة)** button then generates that
person's expected resting pulse (for example about 48 BPM for S1, 96 for S5) instead of a random
58–80.

**What is learned.** For each subject, a small model predicts the pulse expected from the wrist
accelerometer only: how much the wrist moves now, its average over the last 30 s, 2 min and
10 min, the share of the last 5 minutes spent moving, and the time since it last moved (up to
10 minutes). Its target is the dataset's chest-ECG pulse. Never the pulse itself, and never age,
weight or gender. A general model is trained on the other 14 subjects; the personal model is
trained on the person's own data, with the general model's estimate as one more input, so it
learns how this person differs.

**How it was judged** (rule fixed before any result): each recording is cut into 4 time blocks,
and each block is held out in turn; training never uses it or the 2 minutes on either side. A
person's model is kept only if its error on the held-out blocks is lower than the general
model's; otherwise that person uses the general model. The feature counts as better only if the
average error is lower AND the personal model wins for at least 10 of the 15 subjects.

**Result** (mean absolute error in BPM on held-out time blocks; lower is better):

| Subject | Windows | General | Personal | Used | Close / large gap |
|---|---|---|---|---|---|
| S1 | 4603 | 13.97 | 9.78 | personal | ±6.4 / +20 |
| S2 | 4099 | 8.68 | 8.03 | personal | ±5.5 / +20 |
| S3 | 4367 | 7.92 | 9.79 | general (personal not better) | ±6.9 / +20 |
| S4 | 4572 | 8.42 | 8.22 | personal | ±6.2 / +20 |
| S5 | 4649 | 38.50 | 11.92 | personal | ±9.4 / +25.1 |
| S6 | 2622 | 31.79 | 17.52 | personal | ±16.4 / +34.6 |
| S7 | 4668 | 8.83 | 10.95 | general (personal not better) | ±6.2 / +20 |
| S8 | 4037 | 12.79 | 8.95 | personal | ±8.5 / +20 |
| S9 | 4277 | 9.06 | 9.10 | general (personal not better) | ±5 / +20 |
| S10 | 5321 | 9.41 | 9.34 | personal | ±5.4 / +20 |
| S11 | 4521 | 18.22 | 14.71 | personal | ±18 / +35.4 |
| S12 | 3954 | 20.19 | 10.58 | personal | ±8.5 / +20 |
| S13 | 4565 | 9.96 | 10.28 | general (personal not better) | ±5 / +20 |
| S14 | 4476 | 8.39 | 10.05 | general (personal not better) | ±5 / +20 |
| S15 | 3966 | 12.07 | 11.18 | personal | ±6.6 / +20 |
| **Average** | | **14.55** | **10.69** | | |

The personal model wins for 10 of 15 subjects, exactly the minimum the rule asks for.
Most of the gain comes from five people whose pulse is far from the others' (S1, S5, S6, S11, S12;
S5's and S6's median pulse over the whole recording is about 121 BPM, S12's about 60 when still).
For 8 of the other 10 subjects the two models are within 2 BPM of each other, in either direction. An earlier version of the inputs (no floor on movement, time
since moving up to 30 minutes) scored 14.48 vs 10.37 with the same rule and the same 10 wins; we
changed it because in the simulator it expected only 50 BPM at rest for S1 when no movement
history existed yet, not because of these scores. (S1 really does reach about 50 BPM when very
still; the change mainly keeps the inputs within what the recordings contain.)

**How it changes the alerts** (with a person selected; Default is unchanged):

- **Large unexplained gap, inside the limits.** At rest (not moving, and not in the 3 minutes after
  exercise), a pulse that is at least that person's "large gap" above the expected one starts the
  same silent watch as a pulse a little over the limit: never asked if it comes back, one question
  after 120 s if it stays. The LLM judge gets `expected_bpm` and `gap_bpm` and its own question
  ("is it getting worse?"); its early "check now" counts only when code confirms the pulse is still
  rising (5 BPM per minute or more) or 8 BPM higher than at the start. The large gap is the 97.5th
  percentile of how far that person's pulse was above the model's expectation in their held-out
  blocks while not moving, at least 20 BPM. Only a gap ABOVE the expected pulse counts: a pulse
  far below it is shown but not watched, because the watch's estimate is least reliable there.
- **A little over the resting limit, close to expected.** A pulse within the person's "close"
  band (the median held-out error while not moving, at least 5 BPM) of what their model expects
  is watched silently up to 240 s instead of 120 s, as long as it stays close. In practice this
  rarely shows: only S5's expected resting pulse comes near 120, and after exercise the expected
  pulse falls within minutes. In one generated run for S5 it lengthened the watch from 120 s to
  128 s.
- **Unchanged for everyone:** the 40–120 BPM and exercise limits, the forced checks at 30 s
  (below the lower limit, 20 BPM or more outside, rising fast at rest, not coming down after
  exercise, 3rd episode in an hour), the question, the help option, the no-answer path and the
  contact's approval. A gap alert tells the contact the pulse was inside the limits but above
  what was expected for this person; the model's sentence is rejected if it says otherwise.

With `qwen2.5:3b`, 5 runs each on fixed facts: a steady large gap stayed silent 10/10 (still and
light movement), a worsening one was asked early 5/5. Through the simulator for S1, 3 runs each:
a steady 105 BPM was asked at 120 s, a pulse climbing 7 BPM per minute was asked at 42–100 s,
and one that came back to rest was never asked.

**Limits of this evidence.** The models learned from 15 people doing the PPG-DaLiA protocol for
about 2.5 hours each; one recording is not a person's whole life, and a time block can hold an
activity the model never saw for that person. The actual pulse on the watch is the watch's own
estimate (see `models/metrics.json` for its error), not the chest ECG the models were trained
on, so a gap can also come from a wrong estimate. Nobody in the dataset had an emergency: these
numbers show how well the expected pulse is predicted, not how many real problems would be found.

**Retrain** (only needed after changing `data_processing/personal_pulse.py`): download PPG-DaLiA,
unzip it outside the project, then
`python -m data_processing.personal_pulse "path/to/PPG_FieldStudy"`. It rewrites
`models/personal_pulse.joblib` and `models/personal_metrics.json` and prints the table above.

---

## How often the wearer is asked (normal daily activity)

We replayed about 36 hours of PPG-DaLiA recordings (all 15 subjects, about 13 h at rest and
23 h moving) through the detector. In each subject's replay, the watch-estimate model had not
seen that subject. The wearer answered "I'm OK" to every question. We compared three rule sets:
(a) the old fixed limits with no quiet watch, (b) the quiet watch, and (c) the quiet watch plus
the personal gap rule. No rule was changed for this measurement.

| Pulse source | Questions in 36 h | Per hour | (a) / (b) / (c) |
|---|---|---|---|
| Watch estimate | 2 | 0.06 | the same for all three |
| Chest ECG (reference) | 4 | 0.11 | the same for all three |

- Every question came from a forced check, which the quiet watch never delays. So the quiet watch
  and the personal gap rule did not change the count. The gap rule started silent watches
  (246 with the watch estimate, 48 with ECG) and none of them led to a question.
- The recordings contain **no emergencies**, so every question here was unnecessary. These numbers
  say nothing about how many real problems would be caught or missed, and they are not a
  detection accuracy.

**Known limitation: the lower limit of 50 after movement.** For 180 s after at least 45 s of
exercise, the exercise limits (50–180 BPM) apply. A person whose normal sitting pulse is in the
40s is then below the limit. Two of the questions above were caused this way: S1 and S12 had sat
down 2–3 minutes after moving, at 42–45 BPM. Someone with a low resting pulse may be asked right
after activity even though nothing is wrong. With ECG, the other two questions came from one
subject (S5), whose pulse stays high through the recording (187 BPM on the stairs, 129 BPM at
lunch). They came from the rule for repeated episodes: the 3rd and the 5th episode within an
hour.

---

## Limitation: many windows have no usable pulse

We replayed all 15 PPG-DaLiA subjects through the detector: 64,697 windows of 8 s, every 2 s.
The watch pulse came from a model that had not seen that subject. **Only 43% of the windows
showed a pulse.** For the rest:

- **31% failed the quality check.** Every one failed for the same reason: no clear pulse in the
  PPG (`ppg_concentration` below 0.20). None had broken values.
- **26% passed the check but were still shown as "signal lost".** The page keeps that label until
  the signal has been clear for 20 s in a row after a loss of 60 s or more. These windows are
  still checked against the limits, so they can still raise a question.

| Group | Failed the check | Shown as lost | Pulse shown |
|---|---|---|---|
| Rest | 19% | 16% | 65% |
| Movement | 38% | 32% | 30% |
| Sitting | 7% | 5% | 88% |
| Working at a desk | 21% | 15% | 64% |
| Lunch / Driving | 28% | 26% / 22% | 47% / 50% |
| Cycling | 25% | 22% | 53% |
| Walking / Stairs | 43% / 48% | 36% / 34% | 22% / 18% |
| Table soccer | 53% | 45% | 3% |

**The check is not too strict.** Compared with the chest-ECG pulse, the estimate in the windows
it rejected would have been wrong by 12.9 BPM on average, and more than 10 BPM off in 45% of them.
Accepted windows were wrong by 6.5 BPM (18%). At rest the gap is larger: 9.3 BPM (35%) for
rejected windows and 3.4 BPM (7%) for accepted ones. Windows just under the limit
(0.15–0.20) were already more than 10 BPM off in 42% of cases, so a lower limit would mainly show
more wrong pulses. The "signal lost" label is also justified: the windows it hides were wrong by
9.5 BPM (28%), against 4.6 BPM (11%) for windows with a steady clear signal.

**What this means.** During rest the watch shows a pulse most of the time. During walking, stairs
and hand games it often cannot, and the wearer sees "signal lost" instead of a number. The
detector does not guess a pulse from a bad signal; after 60 s without one it asks whether the
watch is on the wrist. A better pulse estimator during movement would help more than a lower
limit. Like the numbers above, this comes from 15 people, one study and one watch.

---

## What the watch reads (30–220 BPM)

The heart-rate model learned from PPG-DaLiA, where the chest-ECG pulse was 42–187 BPM. It can only
output about 53–170 BPM. Before this change a typed 200 read about 170, a typed 220 about 70, and
a typed 35 at rest about 71 ("normal").

**High pulses: a separate peak check.** `data_processing/peak_check.py` looks at the same 8 s
PPG window up to 230 BPM. Only when the signal is clear (60% or more of the power in one narrow
peak), the peak is above 165 BPM, it is not the 2nd harmonic of a normal pulse and, while moving,
it is not the wrist's own rhythm, the watch uses that peak instead of the model. The model is not
retrained, the features do not change, and the typed number still goes through the generated
signal like any other case.

**Low pulses: tried and stopped.** The same check down to 30 BPM was not safe on PPG-DaLiA:

| Low side (peak below 55 BPM, clear signal) | Windows | Model error | Peak error | Peak off by >10 BPM |
|---|---|---|---|---|
| At rest | 1,642 | 3.9 BPM | 5.0 BPM | 8% (often half the real pulse: 70 read as 35) |
| Moving | 172 | 20.9 BPM | 52.3 BPM | 98% |

It would have shown false slow pulses (below 40 BPM in 84 windows, while the ECG was never below
40), and the dataset has no real pulse below 42 BPM to show that a real slow pulse is read. So a
pulse below about 50 BPM is **not detected**.

| High side (peak above 165 BPM, clear signal) | Windows | Model error | Peak error | Worse than the model |
|---|---|---|---|---|
| At rest | 11 | 2.7 BPM | 0.5 BPM | 0 |
| Moving | 35 | 2.1 BPM | 0.4 BPM | 0 |

**PPG-DaLiA before and after** (all 15 subjects, 64,697 windows; the model had not seen the
subject; the wearer answers "I'm OK" to every question):

| | Before | After |
|---|---|---|
| Estimate error, all windows | 8.48 BPM | 8.48 BPM |
| At rest / moving | 4.97 / 12.10 BPM | 4.97 / 12.10 BPM |
| Windows changed by the peak check | | 46 (real pulse 165–174): error 2.3 → 0.5 BPM |
| Questions at rest (13.4 h) | 0 | 0 |
| Questions while moving (22.6 h) | 2 | 2 (the same two) |

PPG-DaLiA has almost no pulse above 174 BPM in clear windows, so pulses of 175–220 BPM were
checked only on generated signals.

**Typed in جرّب حالتك** (the real page, a safe copy of the server with no real calls or
messages; the watch reading after 20 s, and whether the wearer was asked within 60 s; empty
"before" cells were not measured, and in the rows "75 / 80" and "130 / 140" the first value was
measured before and the second after):

| Typed | Still: before | Still: after | Exercise: before | Exercise: after |
|---|---|---|---|---|
| 30 | | 59, not asked | | 82, not asked |
| 35 | 71, not asked | 71, not asked | 82 | 82, not asked |
| 40 | | 50, not asked | | 83, not asked |
| 45 | 51 | 50, not asked | 85 | 85, not asked |
| 50 | | 52, not asked | | 82, not asked |
| 55 | 53 | 57, not asked | 82 | 83, not asked |
| 60 | | 57, not asked | | 83, not asked |
| 75 / 80 | 76 | 82, not asked | 86 | 87, not asked |
| 100 | | 99, not asked | | 99, not asked |
| 120 | | 119, not asked | | 125, not asked |
| 130 / 140 | 133, watched silently | 141, asked at 44 s | 136 | 142, not asked |
| 160 | | 156, asked at 42 s | | 158, not asked |
| 170 | 164, asked at 38 s | 171, asked at 43 s | 168, not asked | 173, not asked |
| 180 | | 176, asked at 36 s | | 178, not asked (exercise limit 180) |
| 190 | | 188, asked at 37 s | | 187, asked at 32 s |
| 200 | | 196, asked at 35 s | | 197, asked at 45 s |
| 210 | | 211, asked at 30 s | | 169–213, asked at 32 s |
| 220 | about 70, not asked | 219, asked at 40 s | 94–169 | 219, asked at 32 s |

**What is detected:** pulses of 50–220 BPM at rest, 100–220 BPM while walking or exercising, and a
very high pulse of 180–220 BPM (it was read as about 170 or 70 before). **What is not detected:** a
slow pulse below about 50 BPM (it reads as 50–70), and a pulse below about 100 BPM during exercise
(it reads as about 82).

### Direct reading of a low typed pulse

So that a judge can still try a slow pulse, **جرّب حالتك** sends a pulse below the signal range
(30–49 BPM still or with light movement, 30–99 BPM with walking or exercise) as a direct number,
the way a real watch would send its own reading. To be clear about what this is:

- The number is **not read from the PPG wave** and does not use the model trained on people's data.
  It only shows what the rest of the system does with such a reading. It does **not** mean that
  the watch can detect a slow pulse; it still cannot (see above).
- Everything after the reading is the same: the movement and the signal check come from the
  generated window, and the same detector, limits, agent and human approval steps run on it.
  No limit, model or rule was changed. A direct reading is never learned as the wearer's resting
  range during patient calibration.
- The page and the watch show **قراءة مباشرة: لم تُقرأ من موجة الإشارة** while it is used. Any
  other button ends it. The server accepts a direct reading only from 30 to below 100 BPM, so a
  pulse of 100 BPM or more always goes through the signal reading.

Measured on the page (safe copy of the server, no real call or message): 35 still → asked after
about 30 s (below the resting limit of 40); 45 still → not asked (inside the limits).

---

## Scenario evaluation (synthetic, not clinical)

`python experiments/scenario_eval.py` runs 14 made-up scenarios through the same path as the
page: the signal reading, the detector, the context judge and the agent with the **real local
model** (`qwen2.5:3b`). Nothing real is sent: dry-run messages to one made-up contact, a
dry-run call, a fixed test hospital, no map service. There is no real waiting: the windows carry
synthetic timestamps; the wearer and the contact answer at once; "no answer" ends the countdown
early. Product code is not changed. The expected result of every scenario was written in the
script **before the first run** and was not changed. Results: `experiments/results/scenario_eval.json`
and `.md`.

**These are synthetic scenarios on generated signals, not a clinical sensitivity or false-alarm
rate.** They show that the rules behave as designed, not how often real emergencies are caught.

| Scenario | Expected (written first) | Result | Seconds to first question |
|---|---|---|---|
| Very high at rest (170) | asked, 28–46 s | asked | 30 |
| Fast rise at rest (+20 BPM/min) | asked, 60–120 s | asked | 82 |
| Weak recovery after exercise (stays 145) | asked, 55–110 s | asked | 90 |
| Very low, direct reading (35) | asked, 28–46 s | asked | 30 |
| Very low through the signal (35) | **missed** (known limit) | missed | – |
| Repeated episodes (3 × 40 s at 130) | asked at the 3rd, 200–245 s | asked | 230 |
| Wearer does not answer (170) | asked, 28–46 s, agent goes on | asked; contact told, call approved (dry run) | 30 |
| A little high at rest (130) | asked once after the silent watch, 140–175 s | asked once | **120** |
| High in exercise within limits (165) | not asked | not asked | – |
| Rest, walking, exercise, one 20 s spike, weak signal | not asked | not asked | – |

- **Detected:** 6 of the 7 danger scenarios. **Missed:** 1, the slow pulse through the PPG wave,
  as expected (see What the watch reads). **False alarms:** 0 in the 6 scenarios that should
  stay quiet (normal and "high in exercise").
- **Not as expected:** "a little high at rest" was asked at 120 s, earlier than the 140–175 s we
  wrote. The silent watch counts its 2 minutes from the first reading over the limit, not after
  the 30 s confirmation, so our expected range was wrong; the behaviour matches the README.
- **Asked again:** in the five danger scenarios where the pulse stays abnormal, the script closes
  each case at once and keeps sending windows, so the wearer is asked again about every 32 s
  (3 to 5 times in total). The script's first rule ("at most one question") marks these as not
  as expected; the first question itself came in the expected time in all of them. On the page, a
  case stays open until it is closed.
- **The local model** decided the "notify the contacts" step in every danger case; the code's
  forced rules made the other decisions.
- **First run:** it had no contact, so the agent's "notify the contacts" step never ran. We added
  one made-up contact (dry run) and a reporting column, and ran it again with the same expected
  results. The table shows the second run; the detection results and times were the same in
  both runs.

---

## Data statement

- **Source.** PPG-DaLiA (Reiss et al., 2019), UCI Machine Learning Repository,
  doi:10.24432/C53890, licence CC BY 4.0: wrist PPG and accelerometer, chest-ECG reference pulse
  and activity labels for 15 anonymised subjects (S1–S15) during everyday activities.
- **Used for.** The heart-rate estimator (`data_processing/train_hr_model.py`, wrist PPG and
  accelerometer to pulse) and the personal expected pulse (`data_processing/personal_pulse.py`,
  wrist accelerometer to pulse). The replay and detector-evaluation tools read it too.
- **Not used.** The questionnaire (age, gender, height, weight, skin type, sport). The subject
  files contain it, but our code takes only the wrist signals, the reference pulse and the
  activity labels from them; no model or file in this repository contains any of it.
- **What is in the repository.** Only trained models and error numbers per subject number. No raw
  recordings, no signals, no subject details. The dataset and any cache made from it stay outside
  the project folder (`*.npz`, `*.pkl` and `PPG_FieldStudy/` are ignored by git; `*.npz` also by
  Docker).
- **No real people.** The simulator generates synthetic signals; "S1"–"S15" are dataset subject
  numbers, not users. No data of team members or anyone else was collected.
- **Known gaps.** 15 adults in one study in Germany; S6's recording is shorter than the others
  (2,622 windows). The models have not been tested on other people, other watches or medical
  conditions.

---

## Key Features

- **Motion-Aware Heart Rate Estimation:** Uses PPG and 3-axis accelerometer data to identify motion-related noise and to apply rest or exercise limits.
- **Signal Quality Assessment:** Evaluates signal reliability before using measurements for emergency detection.
- **Personalized Patient Baseline:** Uses `PatientProfile` to customize resting heart-rate limits and detection persistence for each wearer.
- **Time-Based Emergency Detection:** Evaluates readings over time to reduce false alarms and identify potential emergencies.
- **Human-in-the-Loop Approval:** Requires explicit human approval and a valid `ApprovalToken` before placing a hospital call.
- **Local LLM Planner (optional):** A local model plans the agent's steps within rules the code enforces, with the fixed plan as fallback.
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
for location permission. The browser position is used when granted; when location is denied,
unavailable, or the page is not in a secure context, the backend's configured `LOCATION_LAT` /
`LOCATION_LON` are used (default: central Irbid, a public simulated position). Each sensor window
sends the current location to the local backend, which uses it for hospital lookup and briefings.
The watch shows the position in use (**Live GPS** or **Fallback / Simulated**, with its
coordinates). The event log never stores the location. If the browser's location permission is
allowed, the browser's real position is used; otherwise a fixed simulated position (central
Irbid) is used.

Choose **Normal** (عادي) or **Patient calibration** (button **معايرة على نبضك**: it learns the
wearer's own resting range, as before). In patient mode,
start the resting scenario and let calibration finish (about 15–40 s) before trying the high-rate case.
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

**Twilio trial account:** set `TWILIO_TRIAL_MODE=true` in `.env`. A trial refuses calls that carry
our own text (inline TwiML, error 400), so in trial mode the call uses Twilio's sample template
(`https://webhooks.twilio.com/v1/Voice/Template/voice_text_to_speech`, see
<https://www.twilio.com/docs/usage/trials/try-out-voice>). **The phone then plays Twilio's own
sample message, not our briefing**; our briefing is still shown on the page and kept in the case
log. A trial can only call verified numbers in your own country. If the trial refuses the
`TWILIO_FROM_NUMBER` (Twilio error 21210 or 21212), the same request is sent once more without a
From number; a refused request rings nobody, so it is still one call at most. With
`TWILIO_TRIAL_MODE` blank (paid account) the call reads our briefing, as before.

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
- **Sharing the location with the contact (the wearer's choice).** When the page opens and
  sharing is off, the watch shows a setup step: **تفعيل إرسال الموقع لجهة الاتصال عند
  الطوارئ؟** with **فعّل الموقع** and **بدون موقع**. **فعّل الموقع** asks the browser for the
  location permission and ticks the checkbox under the scenario buttons (**أوافق على إرسال موقعي
  لجهة الاتصال عند الطوارئ**). The choice (only `true`/`false`, never the position) is kept in
  `logs/location_consent.json`, a local file ignored by git, so it stays on after a page reload
  and a restart, and the step does not show again. **بدون موقع** saves nothing, so the step
  shows again next time. Unticking the box turns sharing off (and saves that). The step is hidden
  during any emergency, so it never covers an alert. Only when sharing is on, the contact's ntfy
  alert gets one extra line in plain text: an
  OpenStreetMap link to the same position the hospital search uses. If that is the configured
  position (not the browser's), the line also says **موقع محدد مسبقاً، وليس مباشراً**. When it
  is not ticked, the alert is exactly as before. The position is not saved anywhere, and the
  action buttons, the approval steps, the limits and the rest of the logic are unchanged.
  **Anyone who knows the ntfy topic can see this link**, so tick it only with a topic that is
  kept private, and only when the wearer agrees.
- **Event log (سجل الأحداث).** The simulator keeps a local SQLite file, `logs/history.sqlite3`
  (ignored by git), with the pulse readings, alerts, the wearer check and its answer, approval or
  refusal (and where), recovery back into the limits, and how each case ended. It never stores
  the location, keys, phone numbers, names, the ntfy topic or the wearer's typed words (a typed
  reply is logged only as "a reply"). Under the watch, the closed section **سجل الأحداث** shows
  the latest events and the number of saved readings, with a **مسح السجل** button. It is for
  display only: the detector and the agent do not read it, and if the database fails the watch
  keeps working and the section shows the error. Only the last 20,000 rows are kept (about 11
  hours of readings). Identical events in a row (for example "recovery after exercise" on every
  window while the pulse comes down) are all saved, but the section shows them as one line with
  a count (×N).
- Live browser coordinates are sent to the local bridge and to OpenStreetMap for hospital
  discovery. If location permission is unavailable, the configured simulated coordinates are used.
- Optional LLM assistance can classify free-text responses, compose
  contact/approval/call briefings, and plan the agent's steps within the code's rules. It is not part
  of the safety-critical detector or baseline learner, and it can never dismiss an alert or allow a
  call on its own: a typed reply is dismissed only by the strict "clearly fine" rule above, which also applies
  without the LLM. Without `LLM_API_KEY` and `LLM_MODEL`, or if the local service fails,
  deterministic safeguards, templates and the fixed plan remain active.
- For privacy, LLM requests are restricted to loopback endpoints (`localhost`, `127.0.0.1`, or
  `::1`); public OpenAI/Gemini endpoints are deliberately rejected so heart-rate data, precise
  location, and wearer text are not sent to third parties. The planner is given only the state of
  the case (for example "contacts notified: yes"), never names, phone numbers, location or the
  wearer's words. Settings for Ollama are under Optional: local LLM; any other local
  OpenAI-compatible server works the same way.

- The accelerometer decides which limits apply. At rest: the resting range (40–120 BPM, or the
  patient's). While moving: the exercise limits (50–180 BPM). For 3 minutes after exercise that
  lasted at least 45 s, the exercise limits still apply while the pulse comes down; a short jolt
  of the arm does not count. One minute after exercise the pulse must have dropped at least
  12 BPM, or the resting range applies again. Either way the pulse must stay outside the limits
  for 30 s.
- **Silent watch.** A pulse at rest (still or light movement) less than 20 BPM above the upper
  limit, with none of the forced rules below, is not asked about at 30 s. It is watched silently
  for up to `MILD_WATCH_SECONDS` (120 s) from the first reading over the limit. Back in range: the
  wearer is never asked. Still high at the end: asked once. During the watch the LLM is asked
  again every 20 s one question, "is it getting worse?"; its "check now" counts (never before
  30 s) only when code confirms it: still rising at least 5 BPM per minute, or at least 8 BPM
  higher than at the start of the episode. A missing, invalid or failed answer never makes it ask
  earlier. If a forced rule starts during the watch (for example the pulse goes 20 BPM over), the
  wearer is asked at once. In 5 runs each with `qwen2.5:3b` on fixed facts: steady and still,
  watch silently 5/5; worsening, ask early 10/10 (still and light movement); steady with light
  movement, the model said "check now" 5/5 and code kept watching silently, because nothing
  showed it getting worse.
- **Logged only.** When the wearer is deliberately not asked (exercise within the limits, recovery
  within the limits, the start of a silent watch, back in range during it) one line is printed in
  the server console, kept on the page (last 20) and appended to `logs/monitoring.jsonl` (time,
  event, note and BPM; no name, phone or location). `logs/` is not in git.
- **Reading the situation** (forced cases, and exercise or recovery above the limits). Six seconds
  before the wearer would be checked, the local LLM gets
  the facts the code computed (state, recovery after exercise, rise rate at rest, signal doubt,
  episodes in the last hour; numbers and labels only, no personal data). It answers with the
  state it understood, what explains the reading (light movement, signal doubt, or nothing),
  "watch quietly" or "check now", and a reason. "Watch quietly" delays the check by at most
  30 s, and stands only if the facts confirm the explanation. "Watch quietly" applies only above
  the upper limit: a pulse below the lower limit is always checked at 30 s, and the LLM is not
  asked. The code also checks at once, whatever the LLM says, when a reliable reading is 20 BPM
  or more outside the limits, rises 10 BPM per minute or more while the wrist is still, does
  not come down after exercise, or is the 3rd episode or more in the last hour; and when the
  model misreads the state, gives no valid answer, or is down. These rules are checked again at
  every window while watching quietly. The panel shows the facts the decision used, next to the
  live ones.
- **How the rise is measured.** Only clear readings while the wrist is still (light movement
  does not count), from 8 s after the episode began (each estimate covers 8 s, so the first ones
  still carry the climb into the episode), leaving out readings whose 8 s window overlaps an
  unclear one, and using the median of the slopes between all pairs of readings, so one odd
  estimate cannot make a steady pulse look like it is rising. On generated signals (60 runs
  each), a steady pulse a little over the limit read as "rising fast" in 60% of runs with the
  earlier least-squares slope, and in 7% (still) or 0% (light movement) now; a real rise of
  18–25 BPM per minute is still found in all 60 runs (58 by the 30 s check; in the other 2 the
  check still comes at 30 s, because a still wearer with a clear signal has nothing to explain
  the reading). Without the LLM the
  wearer is checked at 30 s (or, in the silent watch, at its end). `qwen2.5:3b` follows this only roughly; when it is
  unsure it mostly says "check now", the safe side.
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
