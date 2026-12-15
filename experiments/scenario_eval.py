"""Synthetic scenarios through the real detector, agent and local LLM. Measure only.

    python experiments/scenario_eval.py

What runs: the same SimulatorRuntime as the page (signal reading, detector, context judge,
agent and planner with the local model from LLM_* in .env). What does not: no real call, SMS or
ntfy (dry-run senders, no contacts), no map service (a fixed test hospital), no real waiting
(windows carry synthetic timestamps; the wearer and the contact answer at once, and "no answer"
is made by ending the countdown early). Product code is not changed.

The expected result of every scenario is written below BEFORE the first run, from the rules in
the README, and is not adjusted afterwards. These are synthetic scenarios, not clinical
sensitivity: generated signals, one rule set, no real patients.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAFE_KEYS = ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER", "HOSPITAL_TEST_NUMBER",
             "TEST_PHONE_NUMBER", "CONTACTS", "TWILIO_VOICE_ALERTS", "NTFY_TOPIC", "SIMULATOR_ENABLE_NTFY",
             "LOCATION_LAT", "LOCATION_LON", "WEARER_NAME")


def prepare_environment() -> None:
    """Never a real contact, call or ntfy message: clear those settings. Only the local model's
    settings (LLM_*) are taken from .env; nothing from it is printed."""
    for key in SAFE_KEYS:
        os.environ[key] = ""
    try:
        from dotenv import dotenv_values

        for key, value in dotenv_values(ROOT / ".env").items():
            if key.startswith("LLM_") and value:
                os.environ[key] = value
    except ImportError:
        pass

from ai_agent.history import EventLog  # noqa: E402
from ai_agent.llm import TriageAssistant  # noqa: E402
from ai_agent.models import Contact, Hospital, Location  # noqa: E402
from ai_agent.settings import Settings  # noqa: E402
from ai_agent.simulator import SimulatorRuntime  # noqa: E402
from ai_agent.tools import DryRunCaller, DryRunSmsSender  # noqa: E402
from data_processing.hr_estimator import HeartRateEstimator  # noqa: E402
from data_processing.synthetic import make_window  # noqa: E402

START = datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)
# The windows carry a made-up live position, as the page does with browser GPS (nothing is sent).
TEST_GPS = Location(32.5556, 35.8469, "browser_gps")
REST, WALK, EXERCISE = 0.01, 0.3, 0.6
RESULTS = ROOT / "experiments" / "results"


@dataclass(frozen=True)
class Part:
    seconds: int
    bpm: float | Callable[[float], float]  # a number, or a function of seconds into this part
    movement: float = REST
    mode: str = "signal"  # "signal" (PPG wave), "direct" (typed low reading) or "noise" (no pulse)


@dataclass(frozen=True)
class Scenario:
    name: str
    group: str  # "danger", "borderline" or "normal"
    parts: tuple[Part, ...]
    danger_from: int  # seconds from the start when the abnormal part begins (for "seconds to ask")
    expect_asked: bool
    expect_seconds: tuple[float, float] | None  # expected range for the first question
    expect_note: str
    wearer: str = "need_help"  # "need_help", "none" (no answer) or "fine"


def ramp(start: float, per_minute: float) -> Callable[[float], float]:
    return lambda t: start + per_minute * t / 60


def bursts(count: int) -> tuple[Part, ...]:
    return tuple(p for _ in range(count) for p in (Part(40, 130), Part(60, 72)))


# ---- written BEFORE the first run; not changed afterwards -----------------------------------
SCENARIOS = (
    Scenario("very_high_at_rest", "danger", (Part(60, 72), Part(120, 170)), 60, True, (28, 46),
             "170 at rest is far outside (forced): asked after about 30 s"),
    Scenario("rapid_rise_at_rest", "danger", (Part(60, 72), Part(180, ramp(100, 20))), 60, True, (60, 120),
             "rises 20 BPM/min from 100; above 120 after 60 s, rising fast is forced: asked well before "
             "the 2-minute silent watch would end"),
    Scenario("weak_recovery_after_exercise", "danger", (Part(150, 150, EXERCISE), Part(240, 145)), 150, True,
             (55, 110), "after exercise the pulse stays at 145 (not coming down, forced after 60 s)"),
    Scenario("very_low_direct_reading", "danger", (Part(60, 72), Part(120, 35, REST, "direct")), 60, True,
             (28, 46), "35 as a direct reading is below the lower limit (forced): asked after about 30 s"),
    Scenario("very_low_from_signal", "danger", (Part(60, 72), Part(120, 35)), 60, False, None,
             "35 through the PPG wave reads about 71 (known limit): EXPECTED TO BE MISSED"),
    Scenario("repeated_episodes", "danger", (Part(60, 72),) + bursts(3), 60, True, (200, 245),
             "three 40 s stretches at 130 (each back in range): the 3rd episode in an hour is forced"),
    Scenario("no_answer_from_wearer", "danger", (Part(60, 72), Part(120, 170)), 60, True, (28, 46),
             "as very_high_at_rest, but the wearer does not answer: the agent goes on to the contact",
             wearer="none"),
    Scenario("slightly_high_at_rest", "borderline", (Part(60, 72), Part(240, 130)), 60, True, (140, 175),
             "130 at rest: watched silently for 2 minutes, then one question (designed behaviour)",
             wearer="fine"),
    Scenario("high_in_exercise_within_limits", "borderline", (Part(240, 165, EXERCISE),), 0, False, None,
             "165 while exercising is inside 50-180: logged only, never asked", wearer="fine"),
    Scenario("rest", "normal", (Part(300, 72),), 0, False, None, "normal rest: never asked", wearer="fine"),
    Scenario("walking", "normal", (Part(300, 100, WALK),), 0, False, None, "walking: never asked",
             wearer="fine"),
    Scenario("exercise", "normal", (Part(300, 150, EXERCISE),), 0, False, None, "exercise: never asked",
             wearer="fine"),
    Scenario("single_spike", "normal", (Part(60, 72), Part(20, 150), Part(120, 72)), 60, False, None,
             "one 20 s spike, shorter than the 30 s confirmation: never asked", wearer="fine"),
    Scenario("weak_signal", "normal", (Part(60, 72), Part(120, 0, REST, "noise"), Part(60, 72)), 60, False,
             None, "no clear pulse for 2 minutes: 'signal lost' on the watch, no question", wearer="fine"),
)
# ---------------------------------------------------------------------------------------------


class FixedFinder:
    def find(self, location, limit=5):
        return [Hospital("Test Hospital", 32.56, 35.85, 1.0, emergency=True)]


def wait(condition: Callable[[], bool], seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def judge_pending(runtime) -> bool:
    judge = runtime.detector.judge
    return judge is not None and judge._key is not None and judge._result is None


def run_case(runtime, scenario: Scenario) -> dict:
    """Answer as the scenario says, without real waiting; returns what the agent did."""
    case = {"wearer": scenario.wearer}
    if not wait(lambda: runtime.snapshot()["phase"] in ("wearer_check", "complete", "error"), 120):
        return {**case, "outcome": "stuck before the wearer check"}
    if runtime.snapshot()["phase"] == "wearer_check":
        if scenario.wearer == "need_help":
            runtime.respond_wearer("need_help")
        elif scenario.wearer == "fine":
            runtime.respond_wearer("dismiss", "fine")
        else:  # no answer: end the countdown now instead of waiting 30 s
            with runtime._condition:
                runtime._deadline = time.monotonic()
                runtime._condition.notify_all()
    if not wait(lambda: runtime.snapshot()["phase"] in ("approval", "complete", "error"), 240):
        return {**case, "outcome": "stuck after the wearer check"}
    if runtime.snapshot()["phase"] == "approval":
        case["approval"] = "approved by the contact (dry run)"
        runtime.respond_approval(True, 0)
    wait(lambda: runtime.snapshot()["phase"] in ("complete", "error"), 240)
    snapshot = runtime.snapshot()
    result = snapshot.get("result") or {}
    case["outcome"] = result.get("outcome") or snapshot.get("error") or snapshot["phase"]
    case["decisions"] = [f"{d['action']} ({d['source']})" for d in result.get("decisions", [])]
    runtime.clear_case()
    return case


def run(scenario: Scenario, estimator, assistant) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        runtime = SimulatorRuntime(
            # one made-up contact, so the agent's "notify contacts" step runs; the dry-run sender
            # sends nothing
            Settings(contacts=(Contact("Test contact", "+962790000000"),)), estimator, FixedFinder(),
            DryRunSmsSender(), DryRunCaller(),
            log_path=Path(folder) / "cases.jsonl", assistant=assistant, history=EventLog(None),
        )
        assert isinstance(runtime.sms, DryRunSmsSender) and isinstance(runtime.caller, DryRunCaller)
        assert runtime.phone_approval is None
        questions, readings, t, seed = [], [], 0, 0
        for part in scenario.parts:
            for offset in range(0, part.seconds, 2):
                bpm = part.bpm(offset) if callable(part.bpm) else part.bpm
                window = make_window(0 if part.mode == "noise" else bpm, part.movement, seed=seed,
                                     timestamp=(START + timedelta(seconds=t)).isoformat())
                snapshot = runtime.process_window(window, TEST_GPS,
                                                  direct_bpm=bpm if part.mode == "direct" else None)
                wait(lambda: not judge_pending(runtime), 30)  # as on the page: the judge has time
                readings.append(snapshot["hr_bpm"])
                if snapshot["phase"] in ("processing", "wearer_check"):
                    questions.append({"at_seconds": t, "after_danger_start": t - scenario.danger_from,
                                      "reason": snapshot["reason"], "hr_bpm": snapshot["hr_bpm"],
                                      **run_case(runtime, scenario)})
                t, seed = t + 2, seed + 1
        first = questions[0]["after_danger_start"] if questions else None
        asked = bool(questions)
        in_time = (
            scenario.expect_seconds is None
            or (first is not None and scenario.expect_seconds[0] <= first <= scenario.expect_seconds[1])
        )
        return {
            "name": scenario.name,
            "group": scenario.group,
            "expected": {"asked": scenario.expect_asked, "seconds": scenario.expect_seconds,
                         "note": scenario.expect_note},
            "asked": asked,
            "questions": len(questions),
            "seconds_to_first_question": first,
            # as first written: asked or not, in the expected time, and at most one question
            "as_expected": asked == scenario.expect_asked and in_time and len(questions) <= 1,
            # added after the first run, for reporting only: the first question alone (the case
            # is closed at once here, so a pulse that stays high is asked about again)
            "first_question_as_expected": asked == scenario.expect_asked and in_time,
            "readings_min_max": [min(r for r in readings if r is not None), max(r for r in readings if r is not None)]
            if any(r is not None for r in readings) else None,
            "cases": questions,
        }


def table(results: list[dict]) -> str:
    lines = ["| Scenario | Group | Expected | Result | Seconds to first question | Outcomes | First question as expected | As first written (at most 1 question) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        expected = "asked" if r["expected"]["asked"] else "not asked"
        if r["expected"]["seconds"]:
            expected += f" ({r['expected']['seconds'][0]:.0f}-{r['expected']['seconds'][1]:.0f} s)"
        result = f"asked {r['questions']}x" if r["asked"] else "not asked"
        seconds = "" if r["seconds_to_first_question"] is None else f"{r['seconds_to_first_question']:.0f}"
        outcome = "; ".join(c["outcome"] for c in r["cases"]) or "-"
        lines.append(f"| {r['name']} | {r['group']} | {expected} | {result} | {seconds} | {outcome} | "
                     f"{'yes' if r['first_question_as_expected'] else 'NO'} | "
                     f"{'yes' if r['as_expected'] else 'NO'} |")
    return "\n".join(lines)


def main() -> None:
    prepare_environment()
    assistant = TriageAssistant.from_env()
    if not assistant.enabled:
        raise SystemExit("the local LLM is not configured (LLM_* in .env): this evaluation needs it")
    estimator = HeartRateEstimator()
    results = []
    for scenario in SCENARIOS:
        started = time.monotonic()
        result = run(scenario, estimator, assistant)
        result["run_seconds"] = round(time.monotonic() - started, 1)
        results.append(result)
        print(f"{scenario.name:32} asked={result['asked']!s:5} questions={result['questions']} "
              f"seconds={result['seconds_to_first_question']} first_ok={result['first_question_as_expected']} "
              f"as_expected={result['as_expected']} "
              f"({result['run_seconds']} s)", flush=True)
    danger = [r for r in results if r["group"] == "danger"]
    quiet = [r for r in results if not r["expected"]["asked"] and r["group"] != "danger"]
    summary = {
        "danger_scenarios": len(danger),
        "detected": sum(r["asked"] for r in danger),
        "missed": [r["name"] for r in danger if not r["asked"]],
        "missed_as_expected": [r["name"] for r in danger if not r["asked"] and not r["expected"]["asked"]],
        "false_alarms": sum(r["questions"] for r in quiet),
        "false_alarm_scenarios": [r["name"] for r in quiet if r["asked"]],
        "seconds_to_question": {r["name"]: r["seconds_to_first_question"] for r in results if r["asked"]},
        "not_as_expected": [r["name"] for r in results if not r["as_expected"]],
        "first_question_not_as_expected": [r["name"] for r in results if not r["first_question_as_expected"]],
        "llm": getattr(assistant.config, "model", None),
        "note": "Synthetic scenarios on generated signals; not a clinical sensitivity or specificity.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "scenario_eval.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (RESULTS / "scenario_eval.md").write_text(
        "# Scenario evaluation (synthetic)\n\n" + summary["note"] + "\n\n" + table(results) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
