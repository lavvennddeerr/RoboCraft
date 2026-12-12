"""Facts about the wearer's situation, computed by code, that the local LLM reads together.

The detector waits until the pulse has been outside the limits for persist_seconds (30 s) before
it checks on the wearer. Shortly before that moment it hands these facts to the local LLM, which
answers with the state it understood, "watch_quietly" or "check_now", and a reason:

1. state: "still", "light_movement", "exercise" or "recovery" (after real exercise)
2. recovery: is the pulse coming down as expected after exercise (>= 12 BPM in the first minute)?
3. rising_bpm_per_min: how fast the pulse is still rising at rest (during the current abnormal
   stretch, so a jump into it followed by a flat pulse is not "rising")
4. signal doubt: share of unclear windows in the last minute (the existing signal-quality check)
5. episodes_last_hour: how many separate abnormal stretches started in the last hour

"watch_quietly" can only delay the check by one more persist period (hold_seconds, 30 s); after
that the wearer is checked anyway. And code never lets a reliable reading be watched quietly when
it is far outside the limits or getting worse (must_check_now). The LLM must also say what
explains the reading (light movement or signal doubt); "watch_quietly" stands only when the
facts confirm that explanation. Team design choices, not medical rules.
"""
from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Callable

STATES = ("still", "light_movement", "exercise", "recovery")
VERDICTS = ("watch_quietly", "check_now")
EXPLANATIONS = ("light_movement", "signal_doubt", "nothing")

LIGHT_MOVEMENT_G = 0.03  # movement level: below it the wrist is still (at rest: under 0.10 g)
FAR_OUTSIDE_BPM = 20.0  # this far beyond the limit: always check now
RISING_BPM_PER_MIN = 10.0  # rising this fast at rest: always check now
RECOVERY_CHECK_SECONDS = 60.0  # one minute after exercise ends...
RECOVERY_DROP_BPM = 12.0  # ...the pulse should have dropped at least this much
EPISODES_LIMIT = 3  # this many abnormal stretches in the last hour: always check now
EPISODE_GAP_SECONDS = 20.0  # abnormal readings closer than this belong to the same stretch
TREND_SECONDS = 60.0  # rise rate and signal doubt look at the last minute
HOUR = timedelta(hours=1)
MAX_REASON = 160


@dataclass(frozen=True)
class ContextFacts:
    state: str  # one of STATES
    hr_bpm: float | None  # latest clear reading (None: the latest window was unclear)
    limits: tuple[float, float]  # the limits this reading is judged by
    outside_by_bpm: float  # how far outside the limits (0 inside)
    recovery: str  # "not_in_recovery", "too_early", "coming_down" or "not_coming_down"
    recovery_drop_bpm: float | None  # drop since exercise ended (in recovery only)
    rising_bpm_per_min: float | None  # slope at rest over the last minute (None: too few points)
    signal_doubt: str  # "none", "some" or "high"
    unclear_share: float  # share of unclear windows in the last minute
    episodes_last_hour: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["limits"] = list(self.limits)
        return {key: round(value, 1) if isinstance(value, float) else value for key, value in data.items()}


@dataclass(frozen=True)
class Judgement:
    state: str  # the state the judge understood
    verdict: str  # one of VERDICTS
    reason: str
    source: str  # "llm", "code rule" or "fallback"
    explained_by: str = ""  # the LLM's explanation for the reading (one of EXPLANATIONS)

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def must_check_now(facts: ContextFacts) -> str | None:
    """Why the wearer must be checked now whatever the LLM says, or None.

    Only for a reliable reading: these facts come from clear windows only."""
    if facts.recovery == "not_coming_down":
        return "not coming down after exercise"
    if facts.rising_bpm_per_min is not None and facts.rising_bpm_per_min >= RISING_BPM_PER_MIN:
        return f"rising fast at rest ({facts.rising_bpm_per_min:.0f} BPM per minute)"
    if facts.hr_bpm is not None and facts.outside_by_bpm >= FAR_OUTSIDE_BPM:
        return f"far outside the limits ({facts.outside_by_bpm:.0f} BPM beyond)"
    if facts.episodes_last_hour >= EPISODES_LIMIT:
        return f"{facts.episodes_last_hour} episodes in the last hour"
    return None


class ContextTracker:
    """Keeps the last hour of readings and computes ContextFacts. Fed by the detector."""

    def __init__(self) -> None:
        # (time, hr or None when unclear, movement, activity) for the last TREND_SECONDS
        self._recent: deque[tuple[datetime, float | None, float, str]] = deque()
        self._episodes: deque[datetime] = deque()
        self._last_abnormal: datetime | None = None
        self._previous_activity = "rest"
        self._exercise_hr: deque[float] = deque(maxlen=3)  # last clear readings while moving
        self._exercise_end: tuple[datetime, float] | None = None  # (time, pulse) when it stopped

    def add(self, time: datetime, hr: float | None, movement: float, activity: str) -> None:
        """One window. hr is None when the signal was unclear (it is then not used)."""
        if hr is not None:
            if activity == "exercise":
                self._exercise_hr.append(hr)
                self._exercise_end = None
            elif self._previous_activity == "exercise" and activity == "recovery" and self._exercise_hr:
                self._exercise_end = (time, sum(self._exercise_hr) / len(self._exercise_hr))
            if activity == "rest":
                self._exercise_hr.clear()
                self._exercise_end = None
            self._previous_activity = activity
        self._recent.append((time, hr, movement, activity))
        while self._recent and (time - self._recent[0][0]).total_seconds() > TREND_SECONDS:
            self._recent.popleft()

    def note_abnormal(self, time: datetime) -> None:
        """A clear reading outside the limits. A new episode starts after a quiet gap."""
        if self._last_abnormal is None or (time - self._last_abnormal).total_seconds() > EPISODE_GAP_SECONDS:
            self._episodes.append(time)
        self._last_abnormal = time

    def episodes(self, now: datetime) -> int:
        while self._episodes and now - self._episodes[0] > HOUR:
            self._episodes.popleft()
        return len(self._episodes)

    def recovery(self, now: datetime) -> tuple[str, float | None]:
        if self._previous_activity != "recovery" or self._exercise_end is None:
            return "not_in_recovery", None
        ended, peak = self._exercise_end
        clear = [hr for _, hr, _, activity in self._recent if hr is not None and activity == "recovery"][-3:]
        if not clear:
            return "too_early", None
        drop = peak - sum(clear) / len(clear)
        if (now - ended).total_seconds() < RECOVERY_CHECK_SECONDS:
            return "too_early", drop
        return ("coming_down" if drop >= RECOVERY_DROP_BPM else "not_coming_down"), drop

    def rising_rate(self, since: datetime | None = None) -> float | None:
        """Least-squares slope (BPM per minute) of clear readings at rest in the last minute,
        from `since` (the start of the current abnormal stretch) when given."""
        points = [
            (time, hr) for time, hr, _, activity in self._recent
            if hr is not None and activity == "rest" and (since is None or time >= since)
        ]
        if len(points) < 4 or (points[-1][0] - points[0][0]).total_seconds() < 20:
            return None
        start = points[0][0]
        xs = [(time - start).total_seconds() for time, _ in points]
        ys = [hr for _, hr in points]
        mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
        spread = sum((x - mean_x) ** 2 for x in xs)
        if spread == 0:
            return None
        return 60 * sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / spread

    def facts(
        self, now: datetime, activity: str, limits: tuple[float, float], outside_by: float,
        since: datetime | None = None,
    ) -> ContextFacts:
        latest = self._recent[-1] if self._recent else None
        hr = latest[1] if latest is not None else None
        movement = latest[2] if latest is not None else 0.0
        if activity in ("exercise", "recovery"):
            state = activity
        else:
            state = "light_movement" if movement >= LIGHT_MOVEMENT_G else "still"
        recovery, drop = self.recovery(now)
        unclear = sum(1 for _, value, _, _ in self._recent if value is None)
        share = unclear / len(self._recent) if self._recent else 0.0
        doubt = "high" if share >= 0.3 else "some" if unclear else "none"
        return ContextFacts(
            state=state,
            hr_bpm=hr,
            limits=limits,
            outside_by_bpm=outside_by if hr is not None else 0.0,
            recovery=recovery,
            recovery_drop_bpm=drop,
            rising_bpm_per_min=self.rising_rate(since),
            signal_doubt=doubt,
            unclear_share=share,
            episodes_last_hour=self.episodes(now),
        )


SYSTEM = (
    "You help a smartwatch decide whether to check on its wearer now. The pulse has been OUTSIDE "
    "the limits for its activity for almost 30 seconds (outside_by_bpm is how far). It is only a "
    "little outside and fairly steady: code already checks at once when it is far outside, "
    "rising fast, not coming down after exercise, or repeated. Something must explain a pulse "
    "outside the limits, or the wearer must be checked now.\n"
    "Answer with JSON with exactly these keys: state (still, light_movement, exercise or "
    "recovery: as you understand it), explained_by ('light_movement', 'signal_doubt' or "
    "'nothing'), verdict ('watch_quietly' or 'check_now'), reason (one short sentence).\n"
    "Examples:\n"
    '- state light_movement, signal_doubt none -> {"state": "light_movement", "explained_by": '
    '"light_movement", "verdict": "watch_quietly", "reason": "Light movement can explain a pulse '
    'a little over the limit."}\n'
    '- state still, signal_doubt high -> {"state": "still", "explained_by": "signal_doubt", '
    '"verdict": "watch_quietly", "reason": "The signal was often unclear, so the reading may be '
    'wrong."}\n'
    '- state still, signal_doubt none -> {"state": "still", "explained_by": "nothing", "verdict": '
    '"check_now", "reason": "The wearer is still with a clear signal and the pulse is outside '
    'the limits."}\n'
    "Do not diagnose."
)


def judge_with_llm(facts: ContextFacts, assistant) -> Judgement:
    """Ask the local LLM. Any missing or invalid answer means check_now."""
    try:
        answer = assistant.ask_json(SYSTEM, json.dumps(facts.to_dict()))
    except Exception:
        answer = None
    if not isinstance(answer, dict):
        return Judgement(facts.state, "check_now", "LLM fallback: no valid answer", "fallback")
    state, verdict, reason = answer.get("state"), answer.get("verdict"), answer.get("reason")
    explained_by = answer.get("explained_by")
    if (
        state not in STATES or verdict not in VERDICTS or explained_by not in EXPLANATIONS
        or not isinstance(reason, str) or not reason.strip()
    ):
        return Judgement(facts.state, "check_now", "LLM fallback: invalid answer", "fallback")
    return Judgement(state, verdict, _short(reason), "llm", explained_by)


def _short(text: str) -> str:
    text = " ".join(text.split())
    if len(text) <= MAX_REASON:
        return text
    return text[: MAX_REASON - 1].rsplit(" ", 1)[0] + "…"


def explanation_fits(facts: ContextFacts, explained_by: str) -> bool:
    """Do the facts confirm what the LLM says explains the reading?"""
    if explained_by == "light_movement":
        return facts.state == "light_movement"
    if explained_by == "signal_doubt":
        return facts.signal_doubt != "none"
    return False


def final_judgement(facts: ContextFacts, judgement: Judgement | None) -> Judgement | None:
    """Code has the last word: the rules above, a model that misread the state, and a
    "watch_quietly" whose explanation the facts do not confirm."""
    forced = must_check_now(facts)
    if forced is not None:
        return Judgement(
            judgement.state if judgement is not None else facts.state, "check_now", forced, "code rule"
        )
    if judgement is None:
        return None
    if judgement.state != facts.state:
        return Judgement(
            judgement.state, "check_now",
            f"the model read the state as {judgement.state}, code says {facts.state}", "code rule",
            judgement.explained_by,
        )
    if judgement.verdict == "watch_quietly" and not explanation_fits(facts, judgement.explained_by):
        return Judgement(
            judgement.state, "check_now",
            f"nothing in the facts explains the reading (the model said: {judgement.explained_by or 'none'})",
            "code rule", judgement.explained_by,
        )
    return judgement


class BackgroundJudge:
    """Asks the LLM in a background thread, once per episode, so the caller never waits.

    Returns None while the answer is pending. The detector asks a few seconds before it would
    check on the wearer, so the answer (about 0.5 s) is normally ready in time."""

    def __init__(self, assistant, ask: Callable[[ContextFacts, Any], Judgement] = judge_with_llm) -> None:
        self.assistant = assistant
        self._ask = ask
        self._lock = threading.Lock()
        self._key: Any = None
        self._result: Judgement | None = None

    def __call__(self, facts: ContextFacts, episode: Any) -> Judgement | None:
        with self._lock:
            if episode != self._key:
                self._key, self._result = episode, None
                threading.Thread(target=self._run, args=(facts, episode), daemon=True).start()
            return self._result

    def _run(self, facts: ContextFacts, episode: Any) -> None:
        try:
            result = self._ask(facts, self.assistant)
        except Exception:
            result = Judgement(facts.state, "check_now", "LLM fallback: judge failed", "fallback")
        with self._lock:
            if episode == self._key:
                self._result = result
