"""Facts about the wearer's situation, computed by code, that the local LLM reads together.

The detector waits until the pulse has been outside the limits for persist_seconds (30 s) before
it checks on the wearer. Shortly before that moment it hands these facts to the local LLM, which
answers with the state it understood, "watch_quietly" or "check_now", and a reason:

1. state: "still", "light_movement", "exercise" or "recovery" (after real exercise)
2. recovery: is the pulse coming down as expected after exercise (>= 12 BPM in the first minute)?
3. rising_bpm_per_min: how fast the pulse is still rising while the wrist is still (see
   ContextTracker.rising_rate for how a climb into the episode is kept out of it)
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
# While the pulse is only a little above the resting limit, the watch watches silently; the judge
# may then only say whether it is getting worse.
MILD_EXPLANATIONS = ("worsening", "steady")

LIGHT_MOVEMENT_G = 0.03  # movement level: below it the wrist is still (at rest: under 0.10 g)
FAR_OUTSIDE_BPM = 20.0  # this far beyond the limit: always check now
RISING_BPM_PER_MIN = 10.0  # rising this fast at rest: always check now
RECOVERY_CHECK_SECONDS = 60.0  # one minute after exercise ends...
RECOVERY_DROP_BPM = 12.0  # ...the pulse should have dropped at least this much
EPISODES_LIMIT = 3  # this many abnormal stretches in the last hour: always check now
EPISODE_GAP_SECONDS = 20.0  # abnormal readings closer than this belong to the same stretch
TREND_SECONDS = 60.0  # rise rate and signal doubt look at the last minute
# "Getting worse" during the silent watch (both well below the forced-check rules above):
WORSENING_RISE_BPM_PER_MIN = 5.0  # still rising at least this fast at rest, or...
WORSENING_CHANGE_BPM = 8.0  # ...this much higher than at the start of the episode
# Each heart-rate estimate covers an 8 s window, so the first 8 s of an episode still carry the
# climb into it, and a window that overlaps a lost-pulse stretch gives a skewed estimate.
ESTIMATE_WINDOW_SECONDS = 8.0
MIN_RISE_SPAN_SECONDS = 12.0
HOUR = timedelta(hours=1)
MAX_REASON = 160


@dataclass(frozen=True)
class ContextFacts:
    state: str  # one of STATES
    hr_bpm: float | None  # latest clear reading (None: the latest window was unclear)
    limits: tuple[float, float]  # the limits this reading is judged by
    outside_by_bpm: float  # how far outside the limits (0 inside)
    side: str  # where the latest clear reading is: "above", "below" or "inside" the limits
    recovery: str  # "not_in_recovery", "too_early", "coming_down" or "not_coming_down"
    recovery_drop_bpm: float | None  # drop since exercise ended (in recovery only)
    rising_bpm_per_min: float | None  # slope at rest over the last minute (None: too few points)
    signal_doubt: str  # "none", "some" or "high"
    unclear_share: float  # share of unclear windows in the last minute
    episodes_last_hour: int
    # How much higher the pulse is now than at the start of this episode (clear readings at rest,
    # mean of the last 3 minus mean of the first 3; None: fewer than 6 readings yet).
    change_in_episode_bpm: float | None = None
    seconds_outside: float = 0.0  # how long the pulse has been outside the limits
    # Only with a selected person (never for Default): the pulse their learned model expects from
    # the wrist's movement now and over the last minutes, how far the latest clear reading is
    # above it, and whether that gap is large enough to be watched although inside the limits.
    expected_bpm: float | None = None
    gap_bpm: float | None = None
    unexplained_gap: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["limits"] = list(self.limits)
        if self.expected_bpm is None:  # Default: exactly the facts as before
            for key in PERSONAL_KEYS:
                data.pop(key)
        return {key: round(value, 1) if isinstance(value, float) else value for key, value in data.items()}


PERSONAL_KEYS = ("expected_bpm", "gap_bpm", "unexplained_gap")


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
    if facts.side == "below":
        return "below the lower limit (never watched quietly)"
    if facts.recovery == "not_coming_down":
        return "not coming down after exercise"
    if facts.rising_bpm_per_min is not None and facts.rising_bpm_per_min >= RISING_BPM_PER_MIN:
        return f"rising fast while still ({facts.rising_bpm_per_min:.0f} BPM per minute)"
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
        # Readings of the current episode only (bounded: the silent watch lasts minutes at most).
        self._episode: deque[tuple[datetime, float | None, float, str]] = deque(maxlen=600)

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
        self._episode.append((time, hr, movement, activity))

    def note_abnormal(self, time: datetime, continues: bool = False) -> None:
        """A clear reading outside the limits. A new episode starts after a quiet gap, unless
        the detector says the stretch continues (slow windows with nothing in between)."""
        if not continues and (
            self._last_abnormal is None
            or (time - self._last_abnormal).total_seconds() > EPISODE_GAP_SECONDS
        ):
            self._episodes.append(time)
            self._episode.clear()  # a new episode: keep only its own readings
            if self._recent:
                self._episode.append(self._recent[-1])  # this reading (add() came first)
        self._last_abnormal = time

    def start_episode(self, time: datetime) -> None:
        """A silent watch inside the limits (a large gap to the expected pulse): follow its readings
        for "getting worse", without counting it as an episode outside the limits."""
        self._episode.clear()
        if self._recent:
            self._episode.append(self._recent[-1])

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
        """How fast the pulse is still rising while the wrist is still, in BPM per minute.

        The median of the slopes between every pair of readings (Theil-Sen), so one odd estimate
        cannot make a steady pulse look like it is rising. Only clear readings while the wrist is
        still (under LIGHT_MOVEMENT_G), in the last minute; during an episode only from 8 s after
        it started (the climb into it is not a rise that continues); and never a reading whose
        8 s window overlaps an unclear one. None when fewer than 4 readings span 12 s.

        Measured on PPG-like generated signals (60 runs each): a steady pulse a little over the
        limit read as "rising fast" in 60% of the runs with the plain least-squares slope from
        the start of the episode, and in 7% (still) / 0% (light movement) with this one; a real
        rise of 18-25 BPM per minute is still found in all 60 runs (58 by the 30 s check)."""
        unclear = [time for time, hr, _, _ in self._recent if hr is None]
        start = since + timedelta(seconds=ESTIMATE_WINDOW_SECONDS) if since is not None else None
        points = [
            (time, hr) for time, hr, movement, activity in self._recent
            if hr is not None and activity == "rest" and movement < LIGHT_MOVEMENT_G
            and (start is None or time >= start)
            and not any(0 < (time - u).total_seconds() < ESTIMATE_WINDOW_SECONDS for u in unclear)
        ]
        if len(points) < 4 or (points[-1][0] - points[0][0]).total_seconds() < MIN_RISE_SPAN_SECONDS:
            return None
        slopes = sorted(
            (b_hr - a_hr) / (b_time - a_time).total_seconds()
            for i, (a_time, a_hr) in enumerate(points)
            for b_time, b_hr in points[i + 1:]
            if b_time > a_time
        )
        middle = len(slopes) // 2
        median = slopes[middle] if len(slopes) % 2 else (slopes[middle - 1] + slopes[middle]) / 2
        return 60 * median

    def change_in_episode(self, since: datetime | None) -> float | None:
        """How much the pulse went up during this episode: mean of the last 3 clear readings at
        rest minus mean of the first 3, from 8 s after the start. None: fewer than 6 readings."""
        if since is None:
            return None
        start = since + timedelta(seconds=ESTIMATE_WINDOW_SECONDS)
        clear = [hr for time, hr, _, activity in self._episode if hr is not None and activity == "rest" and time >= start]
        if len(clear) < 6:
            return None
        return sum(clear[-3:]) / 3 - sum(clear[:3]) / 3

    def facts(
        self, now: datetime, activity: str, limits: tuple[float, float], outside_by: float,
        since: datetime | None = None, expected: float | None = None, gap_watch: bool = False,
    ) -> ContextFacts:
        latest = self._recent[-1] if self._recent else None
        hr = latest[1] if latest is not None else None
        clear = next((value for _, value, _, _ in reversed(self._recent) if value is not None), None)
        low, high = limits
        side = (
            "inside" if clear is None or low <= clear <= high
            else "below" if clear < low else "above"
        )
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
            side=side,
            recovery=recovery,
            recovery_drop_bpm=drop,
            rising_bpm_per_min=self.rising_rate(since),
            signal_doubt=doubt,
            unclear_share=share,
            episodes_last_hour=self.episodes(now),
            change_in_episode_bpm=self.change_in_episode(since),
            seconds_outside=(now - since).total_seconds() if since is not None else 0.0,
            expected_bpm=expected,
            gap_bpm=clear - expected if expected is not None and clear is not None else None,
            unexplained_gap=gap_watch,
        )


SYSTEM = (
    "You help a smartwatch decide whether to check on its wearer now. The pulse has been ABOVE "
    "the upper limit for its activity for almost 30 seconds (outside_by_bpm is how far). It is only a "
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


SYSTEM_MILD = (
    "You help a smartwatch avoid bothering its wearer. The wearer is at rest and the pulse is only "
    "a little ABOVE the resting limit (outside_by_bpm, under 20). The watch is watching silently "
    "and asks the wearer only if the pulse is still high after the silent watch. Code already "
    "asks at once when the pulse is far outside, rising fast, or repeated. Your only question: is "
    "it getting worse NOW? Say check_now only when the facts show that: rising_bpm_per_min of 5 "
    "or more, or change_in_episode_bpm of 8 or more. Otherwise say watch_quietly.\n"
    "Answer with JSON with exactly these keys: state (still or light_movement, as you understand "
    "it), explained_by ('worsening' or 'steady'), verdict ('watch_quietly' or 'check_now'), "
    "reason (one short sentence).\n"
    "Examples:\n"
    '- rising_bpm_per_min 1, change_in_episode_bpm 2 -> {"state": "still", "explained_by": '
    '"steady", "verdict": "watch_quietly", "reason": "The pulse is a little high but steady."}\n'
    '- rising_bpm_per_min 7, change_in_episode_bpm 9 -> {"state": "still", "explained_by": '
    '"worsening", "verdict": "check_now", "reason": "The pulse keeps going up."}\n'
    "Do not diagnose."
)


# Added to SYSTEM_MILD only when a person is selected (Default keeps the prompt as it was).
PERSONAL_NOTE = (
    "\nThis wearer has a learned profile: expected_bpm is the pulse expected for this person from "
    "their movement now and over the last minutes, and gap_bpm is how far the pulse is above it. "
    "A pulse close to expected is not getting worse by itself."
)

SYSTEM_GAP = (
    "You help a smartwatch avoid bothering its wearer. The pulse is INSIDE the limits, but "
    "gap_bpm above the pulse expected for this person from their movement now and over the last "
    "minutes (expected_bpm, learned from their own recordings). The watch is watching silently "
    "and asks the wearer only if the gap is still there after the silent watch. Your only "
    "question: is it getting worse NOW? Say check_now only when the facts show that: "
    "rising_bpm_per_min of 5 or more, or change_in_episode_bpm of 8 or more. Otherwise say "
    "watch_quietly.\n"
    "Answer with JSON with exactly these keys: state (still, light_movement or recovery, as you "
    "understand it), explained_by ('worsening' or 'steady'), verdict ('watch_quietly' or "
    "'check_now'), reason (one short sentence).\n"
    "Examples:\n"
    '- gap_bpm 35, rising_bpm_per_min 1, change_in_episode_bpm 2 -> {"state": "still", '
    '"explained_by": "steady", "verdict": "watch_quietly", "reason": "Higher than expected but '
    'steady."}\n'
    '- gap_bpm 35, rising_bpm_per_min 7, change_in_episode_bpm 10 -> {"state": "still", '
    '"explained_by": "worsening", "verdict": "check_now", "reason": "The pulse keeps going up."}\n'
    "The size of gap_bpm alone is not a reason either way, and being inside the limits is not a "
    "reason to watch quietly: only rising_bpm_per_min and change_in_episode_bpm decide.\n"
    "Do not diagnose."
)


def is_mild_at_rest(facts: ContextFacts) -> bool:
    """A little above the resting limit, with no forced-check rule: watched silently."""
    return facts.state in ("still", "light_movement") and facts.side == "above" and must_check_now(facts) is None


def is_worsening(facts: ContextFacts) -> str | None:
    """Why code agrees the pulse is getting worse during the silent watch, or None."""
    if facts.rising_bpm_per_min is not None and facts.rising_bpm_per_min >= WORSENING_RISE_BPM_PER_MIN:
        return f"still rising ({facts.rising_bpm_per_min:.0f} BPM per minute)"
    if facts.change_in_episode_bpm is not None and facts.change_in_episode_bpm >= WORSENING_CHANGE_BPM:
        return f"{facts.change_in_episode_bpm:.0f} BPM higher than when it started"
    return None


def mild_judgement(facts: ContextFacts, judgement: Judgement | None, rules: bool = True) -> Judgement | None:
    """During the silent watch the judge may ask early only if code confirms it is getting worse.

    A missing, failed or invalid answer, or "check now" without worsening, keeps the watch going:
    the wearer is still asked at the end of the watch if the pulse is still high. rules=False for
    a watch inside the limits (a gap to the expected pulse): the forced rules are about a pulse
    outside the limits, and they apply as before as soon as it leaves them."""
    forced = must_check_now(facts) if rules else None
    if forced is not None:
        return Judgement(facts.state, "check_now", forced, "code rule")
    if judgement is None:
        return None
    if judgement.verdict == "check_now":
        worse = is_worsening(facts)
        if worse is not None and judgement.source == "llm":
            return Judgement(judgement.state, "check_now", f"getting worse: {worse}", "llm", "worsening")
        return Judgement(
            facts.state, "watch_quietly",
            "keep watching silently: nothing shows it is getting worse"
            + (f" (the model said: {judgement.reason})" if judgement.source == "llm" else ""),
            "code rule", judgement.explained_by,
        )
    return judgement


def judge_with_llm(facts: ContextFacts, assistant) -> Judgement:
    """Ask the local LLM. Any missing or invalid answer means check_now (during the silent watch
    that "check_now" only counts when code confirms it is getting worse, see mild_judgement)."""
    mild = is_mild_at_rest(facts) or facts.unexplained_gap
    explanations = MILD_EXPLANATIONS if mild else EXPLANATIONS
    if facts.unexplained_gap:
        system = SYSTEM_GAP
    elif mild:
        system = SYSTEM_MILD + (PERSONAL_NOTE if facts.expected_bpm is not None else "")
    else:
        system = SYSTEM
    try:
        answer = assistant.ask_json(system, json.dumps(facts.to_dict()))
    except Exception:
        answer = None
    if not isinstance(answer, dict):
        _report(assistant, False, "no valid answer")
        return Judgement(facts.state, "check_now", "LLM fallback: no valid answer", "fallback")
    state, verdict, reason = answer.get("state"), answer.get("verdict"), answer.get("reason")
    explained_by = answer.get("explained_by")
    if (
        state not in STATES or verdict not in VERDICTS or explained_by not in explanations
        or not isinstance(reason, str) or not reason.strip()
    ):
        _report(assistant, False, "invalid answer")
        return Judgement(facts.state, "check_now", "LLM fallback: invalid answer", "fallback")
    _report(assistant, True)
    return Judgement(state, verdict, _short(reason), "llm", explained_by)


def _report(assistant, used_model: bool, problem: str | None = None) -> None:
    """Tell the assistant how the context-judge job went, for the per-job status."""
    report = getattr(assistant, "report_job", None)
    if callable(report):
        warning = None if used_model else f"local LLM context_judge {problem}; check now used"
        report("context_judge", used_model, warning)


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
