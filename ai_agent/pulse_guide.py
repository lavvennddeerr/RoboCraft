"""The "دليل النبض" button on the watch: which general information page fits the reading now.

Information only. It never changes detection, questions, alerts, calls or notifications, and the
ranges below are NOT the alert limits (those stay 40-120 at rest, 50-180 while moving).

- Four cases: normal, high at rest, high during exercise, low. Their ranges are the usual ones the
  linked Mayo Clinic pages describe: a normal resting pulse of 60 to 100 beats per minute, faster
  than 100 at rest (tachycardia), slower than 60 (bradycardia).
- The local model picks the case from watch data only (pulse, movement, trend, expected pulse).
  It returns a case name and nothing else: no medical text. Code checks that the name fits the
  data; when it does not, when the model is off, or after 10 s, code picks.
- The model is asked only when the button is pressed, and only when the watch is not watching an
  episode or handling a case, so it can never delay the judge before a question.
- The link is a fixed page address plus a fixed text fragment (#:~:text=) that highlights the
  matching sentence: no data of the wearer goes into it. Our tools could not read the pages (the
  site refuses automated requests); the phrases come from a web search of the pages.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from typing import Any

NORMAL_LOW_BPM = 60.0  # information only (the pages), not the alert limits
NORMAL_HIGH_BPM = 100.0
MOVING_G = 0.10  # the same "moving" line the detector uses
LIGHT_G = 0.05
BORDER_BPM = 3.0  # this close to 60 or 100, either neighbouring case fits
CLOSE_TO_EXPECTED_BPM = 5.0
MODEL_SECONDS = 10.0

PAGES = {
    "normal": "https://www.mayoclinic.org/ar/healthy-lifestyle/fitness/expert-answers/heart-rate/faq-20057979",
    "high": "https://www.mayoclinic.org/ar/diseases-conditions/tachycardia/symptoms-causes/syc-20355127",
    "low": "https://www.mayoclinic.org/ar/diseases-conditions/bradycardia/symptoms-causes/syc-20355474",
}
CASES = {
    # name: (page, short line shown on the watch)
    "normal": ("normal", "طبيعي أثناء الراحة (60–100)"),
    "high_rest": ("high", "أعلى من 100 أثناء الراحة"),
    "high_exercise": ("high", "مرتفع مع الحركة، وهذا متوقع"),
    "low": ("low", "أقل من 60"),
}
# Words that mark the part about each range, for #:~:text= (the browser highlights them). Our
# tools could not open the pages; these phrases were found through a web search of the pages.
# If a page changes its wording, the browser simply opens the page without highlighting.
FRAGMENTS: dict[str, str | None] = {
    "normal": "بين 60 و 100 نبضة",
    "high_rest": "تزيد عن 100 نبضة",
    "high_exercise": "أثناء ممارسة التمارين أو استجابة للتوتر",
    "low": "أقل من 60 نبضة",
}

SYSTEM = (
    "You choose which general information page fits a smartwatch reading. Answer JSON with exactly "
    'one key, "case", whose value is one of: "normal", "high_rest", "high_exercise", "low". '
    "Ranges: normal is 60 to 100 beats per minute; low is under 60. Over 100 depends ONLY on "
    "movement_g: under 0.10 means the wrist is still, so it is high_rest; 0.10 or more means the "
    "wearer is moving, so it is high_exercise. A high pulse is NOT exercise unless movement_g is "
    "0.10 or more. expected_bpm, when given, is the pulse this person usually has now.\n"
    "Examples:\n"
    '- pulse_bpm 130, movement_g 0.01 -> {"case": "high_rest"}\n'
    '- pulse_bpm 115, movement_g 0.03 -> {"case": "high_rest"}\n'
    '- pulse_bpm 150, movement_g 0.6 -> {"case": "high_exercise"}\n'
    '- pulse_bpm 72, movement_g 0.01 -> {"case": "normal"}\n'
    '- pulse_bpm 45, movement_g 0.01 -> {"case": "low"}\n'
    "Write nothing else: no advice, no diagnosis, no other text."
)


@dataclass(frozen=True)
class Guide:
    case: str
    source: str  # "llm" or "code"
    note: str  # why code picked, when it did

    def to_dict(self, hr: float, movement: float) -> dict[str, Any]:
        page, line = CASES[self.case]
        return {
            "case": self.case,
            "line": line,
            "source": self.source,
            "note": self.note,
            "hr_bpm": round(hr),
            "movement": movement_name(movement),
            "url": link(self.case),
            "highlighted": FRAGMENTS[self.case] is not None,
        }


def movement_name(movement: float) -> str:
    if movement >= MOVING_G:
        return "حركة"
    return "حركة خفيفة" if movement >= LIGHT_G else "ساكن"


def link(case: str) -> str:
    """The page for a case, with its text fragment when one is known. Never any reading."""
    from urllib.parse import quote

    url = PAGES[CASES[case][0]]
    fragment = FRAGMENTS[case]
    return f"{url}#:~:text={quote(fragment, safe='')}" if fragment else url


def code_case(hr: float, movement: float) -> str:
    if hr < NORMAL_LOW_BPM:
        return "low"
    if hr > NORMAL_HIGH_BPM:
        return "high_exercise" if movement >= MOVING_G else "high_rest"
    return "normal"


def fits(case: str, hr: float, movement: float, expected: float | None) -> bool:
    """Does the model's case fit the data? Near a border either side fits; the expected pulse
    can make a pulse just outside 60-100 'normal' for this person."""
    near_expected = expected is not None and abs(hr - expected) <= CLOSE_TO_EXPECTED_BPM
    if case == "low":
        return hr < NORMAL_LOW_BPM + BORDER_BPM
    if case == "normal":
        return NORMAL_LOW_BPM - BORDER_BPM <= hr <= NORMAL_HIGH_BPM + BORDER_BPM or near_expected
    if case == "high_rest":
        return hr > NORMAL_HIGH_BPM - BORDER_BPM and movement < MOVING_G
    if case == "high_exercise":
        return hr > NORMAL_HIGH_BPM - BORDER_BPM and movement >= LIGHT_G
    return False


def choose(
    hr: float, movement: float, trend: list[float], expected: float | None,
    assistant: Any = None, use_model: bool = True, seconds: float = MODEL_SECONDS,
) -> Guide:
    """The case for this reading: the model's when it fits the data, else code's."""
    fallback = code_case(hr, movement)
    if not use_model:
        return Guide(fallback, "code", "the watch is busy; model not asked")
    if assistant is None or not getattr(assistant, "enabled", False):
        return Guide(fallback, "code", "model off")
    facts = {
        "pulse_bpm": round(hr, 1),
        "movement_g": round(movement, 3),
        "trend_bpm": [round(value) for value in trend[-10:] if math.isfinite(value)],
        "expected_bpm": round(expected, 1) if expected is not None else None,
    }
    answer: list[Any] = []

    def ask() -> None:
        try:
            answer.append(assistant.ask_json(SYSTEM, json.dumps(facts)))
        except Exception:
            answer.append(None)

    worker = threading.Thread(target=ask, name="pulse-guide", daemon=True)
    worker.start()
    worker.join(seconds)
    if not answer:
        return Guide(fallback, "code", "model took more than 10 s")
    reply = answer[0]
    case = reply.get("case") if isinstance(reply, dict) else None
    if not isinstance(case, str) or case not in CASES:
        return Guide(fallback, "code", "model answer was not a case name")
    if not fits(case, hr, movement, expected):
        return Guide(fallback, "code", f"model said {case}, which does not fit the reading")
    return Guide(case, "llm", "")
