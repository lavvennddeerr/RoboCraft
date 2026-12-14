import json
import threading
import time
import unittest
from datetime import timedelta

from ai_agent.context import (
    BackgroundJudge,
    ContextFacts,
    ContextTracker,
    Judgement,
    final_judgement,
    judge_with_llm,
    must_check_now,
)
from ai_agent.detector import DetectorConfig, EmergencyDetector, Reading
from tests.test_detector import (
    EXERCISE, HIGH_AT_REST, LOW_AT_REST, NO_PULSE, REST, START, alert_times, cooling, moving, resting, run,
)

MILD_AT_REST = {"hr_bpm": 130, "movement_g": 0.01, "concentration": 0.5}  # 10 BPM over 120
LIGHT = {"hr_bpm": 130, "movement_g": 0.05, "concentration": 0.5}
OLD_HOLD = DetectorConfig(mild_watch_seconds=0)  # no silent watch: the 30 s check and LLM hold


def facts(**changes):
    base = dict(
        state="still", hr_bpm=130.0, limits=(40.0, 120.0), outside_by_bpm=10.0, side="above",
        recovery="not_in_recovery", recovery_drop_bpm=None, rising_bpm_per_min=0.0,
        signal_doubt="none", unclear_share=0.0, episodes_last_hour=1,
    )
    base.update(changes)
    return ContextFacts(**base)


class Judge:
    """Stands in for the LLM: always the same answer; records the facts it was given."""

    def __init__(self, verdict="watch_quietly", state=None, error=False, explained_by=None):
        self.verdict, self.state, self.error = verdict, state, error
        self.explained_by = explained_by  # None: what the facts show
        self.calls = []

    def __call__(self, facts, episode):
        self.calls.append((facts, episode))
        if self.error:
            raise RuntimeError("model crashed")
        if self.verdict is None:
            return None  # still thinking
        explained = self.explained_by or (
            "light_movement" if facts.state == "light_movement"
            else "signal_doubt" if facts.signal_doubt != "none" else "nothing"
        )
        return Judgement(self.state or facts.state, self.verdict, "test", "llm", explained)


def last_facts(parts, detector=None):
    detector = detector or EmergencyDetector()
    run(detector, parts)
    return detector.facts


class FactsTests(unittest.TestCase):
    def test_state_still_light_movement_exercise_recovery(self):
        self.assertEqual(last_facts([(20, REST)]).state, "still")
        self.assertEqual(last_facts([(20, LIGHT)]).state, "light_movement")
        self.assertEqual(last_facts([(20, EXERCISE)]).state, "exercise")
        self.assertEqual(last_facts([(120, EXERCISE), (10, resting(140))]).state, "recovery")

    def test_recovery_coming_down_or_not(self):
        early = last_facts([(120, EXERCISE), (20, resting(140))])
        self.assertEqual(early.recovery, "too_early")
        good = last_facts([(120, EXERCISE), *cooling(150, 130), (4, resting(130))])
        self.assertEqual(good.recovery, "coming_down")
        self.assertGreaterEqual(good.recovery_drop_bpm, 12)
        stuck = last_facts([(120, EXERCISE), (64, HIGH_AT_REST)])
        self.assertEqual(stuck.recovery, "not_coming_down")
        self.assertEqual(last_facts([(20, REST)]).recovery, "not_in_recovery")

    def test_a_jump_followed_by_a_flat_pulse_is_not_rising(self):
        detector = EmergencyDetector()
        run(detector, [(40, REST), (26, MILD_AT_REST)])
        self.assertAlmostEqual(detector.facts.rising_bpm_per_min, 0, delta=0.1)

    def test_the_climb_into_an_episode_is_not_a_rise(self):
        # The pulse climbs to 130 and stays there (with the usual 1-2 BPM jitter). The plain
        # least-squares slope from the start of the episode read this as about 11 BPM per minute.
        climb = [72, 85, 100, 112, 121, 125, 128, 129]
        steady = [130, 131.5, 130.5, 132, 130.5, 131, 132, 130.5, 131.5, 130, 132, 131]
        parts = [(2, resting(hr)) for hr in climb + steady]
        judge = Judge("check_now")
        run(EmergencyDetector(judge=judge), parts)
        self.assertTrue(judge.calls)  # no code rule fired: the model was asked
        self.assertLess(judge.calls[0][0].rising_bpm_per_min, 10)

    def test_a_steady_pulse_with_one_odd_estimate_is_not_rising(self):
        values = [130, 130.5, 131, 130, 130.5, 131, 130, 130.5, 131, 130, 138, 130.5, 131, 130]
        parts = [(20, REST)] + [(2, resting(hr)) for hr in values]
        self.assertLess(last_facts(parts).rising_bpm_per_min, 10)

    def test_light_movement_never_counts_as_rising_while_still(self):
        ramp = [(2, {**LIGHT, "hr_bpm": 100 + 20 * i * 2 / 60}) for i in range(60)]  # 20 BPM per minute
        judge = Judge("check_now")
        detector = EmergencyDetector(judge=judge)
        run(detector, ramp)
        self.assertIsNone(judge.calls[0][0].rising_bpm_per_min)
        self.assertNotIn("rising", detector.judgement.reason)

    def test_readings_whose_window_overlaps_an_unclear_one_are_left_out(self):
        tracker = ContextTracker()
        for i, hr in enumerate([130, 130, 130, None, 160, 160, 130, 130, 130, 130, 130]):
            tracker.add(START + timedelta(seconds=2 * i), hr, 0.01, "rest")
        self.assertAlmostEqual(tracker.rising_rate(), 0, delta=0.1)  # the two 160s are skipped

    def test_rising_rate_at_rest(self):
        ramp = [(2, resting(80 + 20 * i * 2 / 60)) for i in range(30)]  # 20 BPM per minute
        self.assertAlmostEqual(last_facts(ramp).rising_bpm_per_min, 20, delta=0.5)
        self.assertAlmostEqual(last_facts([(60, REST)]).rising_bpm_per_min, 0, delta=0.1)
        self.assertIsNone(last_facts([(4, REST)]).rising_bpm_per_min)  # too few readings
        self.assertIsNone(last_facts([(60, EXERCISE)]).rising_bpm_per_min)  # only at rest

    def test_signal_doubt_from_the_signal_quality_check(self):
        self.assertEqual(last_facts([(60, REST)]).signal_doubt, "none")
        some = last_facts([(50, REST), (4, NO_PULSE), (6, REST)])
        self.assertEqual(some.signal_doubt, "some")
        high = last_facts([(30, REST), (30, NO_PULSE)])
        self.assertEqual(high.signal_doubt, "high")
        self.assertGreaterEqual(high.unclear_share, 0.3)
        self.assertIsNone(high.hr_bpm)  # the latest window was unclear: no reading to trust

    def test_episodes_in_the_last_hour(self):
        spike = [(10, HIGH_AT_REST), (30, REST)]  # short: never an alert
        detector = EmergencyDetector()
        run(detector, spike * 3)
        self.assertEqual(detector.facts.episodes_last_hour, 3)
        tracker = ContextTracker()
        tracker.note_abnormal(START)
        tracker.note_abnormal(START + timedelta(seconds=10))  # same stretch
        self.assertEqual(tracker.episodes(START + timedelta(seconds=10)), 1)
        self.assertEqual(tracker.episodes(START + timedelta(hours=1, seconds=1)), 0)

    def test_episode_history_survives_closing_a_case_but_not_a_reset(self):
        detector = EmergencyDetector()
        run(detector, [(10, HIGH_AT_REST), (30, REST)])
        detector.reset(keep_history=True)
        self.assertEqual(detector.context.episodes(START + timedelta(seconds=40)), 1)
        detector.reset()
        self.assertEqual(detector.context.episodes(START + timedelta(seconds=40)), 0)

    def test_facts_hold_only_numbers_and_labels(self):
        data = last_facts([(40, MILD_AT_REST)]).to_dict()
        self.assertEqual(
            set(data),
            {"state", "hr_bpm", "limits", "outside_by_bpm", "side", "recovery", "recovery_drop_bpm",
             "rising_bpm_per_min", "signal_doubt", "unclear_share", "episodes_last_hour",
             "change_in_episode_bpm", "seconds_outside"},
        )
        json.dumps(data)  # can be sent to the local model as it is


class CodeRuleTests(unittest.TestCase):
    def test_reliable_reading_far_outside_or_worsening_must_be_checked(self):
        self.assertIn("far outside", must_check_now(facts(outside_by_bpm=20)))
        self.assertIn("rising fast", must_check_now(facts(rising_bpm_per_min=10)))
        self.assertIn("not coming down", must_check_now(facts(state="recovery", recovery="not_coming_down")))
        self.assertIn("3 episodes", must_check_now(facts(episodes_last_hour=3)))
        self.assertIsNone(must_check_now(facts()))
        self.assertIsNone(must_check_now(facts(outside_by_bpm=19.9, rising_bpm_per_min=9.9, episodes_last_hour=2)))

    def test_code_overrides_the_model(self):
        quiet = Judgement("still", "watch_quietly", "looks calm", "llm", "signal_doubt")
        forced = final_judgement(facts(outside_by_bpm=25, signal_doubt="some"), quiet)
        self.assertEqual((forced.verdict, forced.source), ("check_now", "code rule"))
        misread = final_judgement(facts(state="still"), Judgement("exercise", "watch_quietly", "x", "llm"))
        self.assertEqual((misread.verdict, misread.source), ("check_now", "code rule"))
        self.assertIn("exercise", misread.reason)
        self.assertEqual(final_judgement(facts(signal_doubt="some"), quiet), quiet)
        self.assertIsNone(final_judgement(facts(), None))

    def test_watch_quietly_needs_an_explanation_the_facts_confirm(self):
        def verdict(situation, explained_by):
            judgement = Judgement(situation.state, "watch_quietly", "x", "llm", explained_by)
            return final_judgement(situation, judgement)

        light, doubt, clear = facts(state="light_movement"), facts(signal_doubt="high"), facts()
        self.assertEqual(verdict(light, "light_movement").verdict, "watch_quietly")
        self.assertEqual(verdict(doubt, "signal_doubt").verdict, "watch_quietly")
        for situation, explained_by in ((clear, "nothing"), (clear, "light_movement"),
                                        (clear, "signal_doubt"), (light, "signal_doubt"), (doubt, "")):
            with self.subTest(state=situation.state, doubt=situation.signal_doubt, explained_by=explained_by):
                result = verdict(situation, explained_by)
                self.assertEqual((result.verdict, result.source), ("check_now", "code rule"))
                self.assertIn("explains", result.reason)
        check = Judgement("still", "check_now", "x", "llm", "nothing")
        self.assertEqual(final_judgement(clear, check), check)  # check_now needs no explanation


class LLMAnswerTests(unittest.TestCase):
    class Assistant:
        def __init__(self, answer=None, error=False):
            self.answer, self.error, self.prompts, self.systems = answer, error, [], []

        def ask_json(self, system, prompt):
            self.systems.append(system)
            self.prompts.append(prompt)
            if self.error:
                raise RuntimeError("down")
            return self.answer

    def test_valid_answer(self):
        assistant = self.Assistant({"state": "recovery", "explained_by": "signal_doubt",
                                    "verdict": "watch_quietly", "reason": "  strap  loose "})
        judgement = judge_with_llm(facts(state="recovery", signal_doubt="high"), assistant)
        self.assertEqual(
            judgement, Judgement("recovery", "watch_quietly", "strap loose", "llm", "signal_doubt")
        )
        self.assertEqual(json.loads(assistant.prompts[0])["state"], "recovery")
        self.assertNotIn("worsening", assistant.systems[0])

    def test_a_mild_pulse_at_rest_gets_the_getting_worse_question(self):
        assistant = self.Assistant({"state": "still", "explained_by": "steady",
                                    "verdict": "watch_quietly", "reason": "steady"})
        judgement = judge_with_llm(facts(), assistant)
        self.assertEqual(judgement, Judgement("still", "watch_quietly", "steady", "llm", "steady"))
        self.assertIn("getting worse", assistant.systems[0])
        old_answer = {"state": "still", "explained_by": "nothing", "verdict": "watch_quietly", "reason": "x"}
        self.assertEqual(judge_with_llm(facts(), self.Assistant(old_answer)).source, "fallback")

    def test_any_bad_answer_means_check_now(self):
        good = {"state": "still", "explained_by": "nothing", "verdict": "check_now", "reason": "x"}
        for answer in (None, "text", {}, {**good, "state": "running"}, {**good, "verdict": "ignore"},
                       {**good, "reason": " "}, {**good, "explained_by": "tiredness"},
                       {key: value for key, value in good.items() if key != "explained_by"}):
            with self.subTest(answer=answer):
                judgement = judge_with_llm(facts(), self.Assistant(answer))
                self.assertEqual((judgement.verdict, judgement.source), ("check_now", "fallback"))
        crashed = judge_with_llm(facts(), self.Assistant(error=True))
        self.assertEqual((crashed.verdict, crashed.source), ("check_now", "fallback"))

    def test_reason_is_kept_short(self):
        assistant = self.Assistant({"state": "still", "explained_by": "steady", "verdict": "check_now",
                                    "reason": "word " * 100})
        reason = judge_with_llm(facts(), assistant).reason
        self.assertLessEqual(len(reason), 160)
        self.assertTrue(reason.endswith("word…"))


class WatchQuietlyTests(unittest.TestCase):
    """With the silent watch off (mild_watch_seconds=0, the old behaviour, still used for exercise
    and recovery): the judge can delay the check by one more 30 s at most; code overrides it."""

    def test_without_a_judge_nothing_changes(self):
        self.assertEqual(alert_times(run(EmergencyDetector(OLD_HOLD), [(90, MILD_AT_REST)])), [30])

    def test_watch_quietly_delays_the_check_by_30_s_at_most(self):
        judge = Judge("watch_quietly")
        results = run(EmergencyDetector(OLD_HOLD, judge=judge), [(120, LIGHT)])
        self.assertEqual(alert_times(results), [60])
        self.assertEqual({d.reason for t, d in results if 30 <= t < 60}, {"watching_quietly"})
        self.assertEqual(judge.calls[0][0].state, "light_movement")
        self.assertEqual(len({episode for _, episode in judge.calls}), 1)  # one episode

    def test_the_judge_is_asked_a_few_seconds_before_the_check(self):
        judge = Judge("check_now")
        detector = EmergencyDetector(OLD_HOLD, judge=judge)
        results = run(detector, [(90, MILD_AT_REST)])
        self.assertEqual(alert_times(results), [30])
        self.assertEqual(judge.calls[0][0].episodes_last_hour, 1)
        first_call = next(t for t, d in results if d.seconds_abnormal >= 24)
        self.assertEqual(first_call, 24)
        self.assertEqual(detector.judgement.source, "llm")

    def test_far_outside_the_limits_is_never_watched_quietly(self):
        detector = EmergencyDetector(OLD_HOLD, judge=Judge("watch_quietly"))
        self.assertEqual(alert_times(run(detector, [(90, HIGH_AT_REST)])), [30])  # 150: 30 over
        self.assertEqual(detector.judgement.source, "code rule")
        self.assertIn("far outside", detector.judgement.reason)

    def test_a_still_wearer_with_a_clear_signal_is_not_watched_quietly(self):
        detector = EmergencyDetector(OLD_HOLD, judge=Judge("watch_quietly", explained_by="nothing"))
        self.assertEqual(alert_times(run(detector, [(90, MILD_AT_REST)])), [30])
        self.assertIn("explains", detector.judgement.reason)

    def test_getting_worse_while_watched_quietly_is_checked_at_once(self):
        detector = EmergencyDetector(OLD_HOLD, judge=Judge("watch_quietly"))
        results = run(detector, [(40, LIGHT), (20, {**LIGHT, "hr_bpm": 150})])
        self.assertEqual(alert_times(results), [40])  # the first window at 150

    def test_below_the_lower_limit_is_never_watched_quietly(self):
        self.assertIn("below the lower limit", must_check_now(facts(side="below", outside_by_bpm=2)))
        for parts in ([(90, LOW_AT_REST)], [(90, moving(45))], [(90, {**LIGHT, "hr_bpm": 36})]):
            with self.subTest(hr=parts[0][1]["hr_bpm"]):
                judge = Judge("watch_quietly", explained_by="light_movement")
                detector = EmergencyDetector(OLD_HOLD, judge=judge)
                self.assertEqual(alert_times(run(detector, parts)), [30])
                self.assertEqual(judge.calls, [])  # the model is not even asked
                self.assertIn("below the lower limit", detector.judgement.reason)
                self.assertEqual(detector.judgement_facts.side, "below")

    def test_the_decision_keeps_the_facts_it_used(self):
        detector = EmergencyDetector(OLD_HOLD, judge=Judge("check_now"))
        run(detector, [(30, LIGHT)])
        used = detector.judgement_facts
        self.assertEqual(detector.judgement.source, "llm")
        run(detector, [(20, EXERCISE)], offset=30)  # the alert is open; the live facts move on
        self.assertEqual(detector.facts.state, "exercise")
        self.assertIs(detector.judgement_facts, used)
        self.assertEqual(used.state, "light_movement")

    def test_a_later_window_replaces_an_earlier_code_rule(self):
        # Far outside at 24-26 s (code rule), then back to a little over: the model's
        # "watch quietly" is what decides, and what is shown.
        parts = [(24, LIGHT), (4, {**LIGHT, "hr_bpm": 150}), (60, LIGHT)]
        judge = Judge("watch_quietly")
        detector = EmergencyDetector(OLD_HOLD, judge=judge)
        results = run(detector, parts)
        self.assertEqual(judge.calls[0][0].outside_by_bpm, 30)  # asked ahead while the rule fired
        self.assertEqual(alert_times(results), [60])
        self.assertEqual((detector.judgement.source, detector.judgement.verdict), ("llm", "watch_quietly"))
        self.assertEqual(detector.judgement_facts.outside_by_bpm, 10)

    def test_rising_fast_at_rest_is_never_watched_quietly(self):
        ramp = [(2, resting(100 + 20 * i * 2 / 60)) for i in range(60)]  # 20 BPM per minute
        detector = EmergencyDetector(OLD_HOLD, judge=Judge("watch_quietly"))
        results = run(detector, ramp)
        first_abnormal = next(t for t, d in results if d.status == "watching")
        self.assertEqual(alert_times(results), [first_abnormal + 30])
        self.assertIn("rising fast", detector.judgement.reason)

    def test_not_coming_down_after_exercise_is_never_watched_quietly(self):
        # 139 BPM: only 11 BPM below the exercise pulse, and 19 BPM over the resting range.
        detector = EmergencyDetector(OLD_HOLD, judge=Judge("watch_quietly", state="recovery"))
        self.assertEqual(alert_times(run(detector, [(120, EXERCISE), (120, resting(139))])), [210])
        self.assertIn("not coming down", detector.judgement.reason)

    def test_repeated_episodes_are_never_watched_quietly(self):
        spikes = [(10, MILD_AT_REST), (30, REST)] * 2  # two short episodes, no alert
        detector = EmergencyDetector(OLD_HOLD, judge=Judge("watch_quietly"))
        results = run(detector, [*spikes, (60, MILD_AT_REST)])
        self.assertEqual(alert_times(results), [80 + 30])
        self.assertIn("3 episodes", detector.judgement.reason)

    def test_a_model_that_misreads_the_state_is_overruled(self):
        detector = EmergencyDetector(OLD_HOLD, judge=Judge("watch_quietly", state="exercise"))
        self.assertEqual(alert_times(run(detector, [(90, MILD_AT_REST)])), [30])
        self.assertEqual(detector.judgement.source, "code rule")

    def test_a_crashed_judge_means_check_now(self):
        detector = EmergencyDetector(OLD_HOLD, judge=Judge(error=True))
        self.assertEqual(alert_times(run(detector, [(90, MILD_AT_REST)])), [30])
        self.assertEqual(detector.judgement.source, "fallback")

    def test_a_judge_that_never_answers_delays_by_30_s_at_most(self):
        self.assertEqual(alert_times(run(EmergencyDetector(OLD_HOLD, judge=Judge(None)), [(120, LIGHT)])), [60])

    def test_light_movement_and_signal_doubt_reach_the_judge(self):
        judge = Judge("watch_quietly")
        run(EmergencyDetector(OLD_HOLD, judge=judge), [(90, LIGHT)])
        self.assertEqual(judge.calls[0][0].state, "light_movement")
        judge = Judge("watch_quietly")
        doubtful = [(4, MILD_AT_REST), (4, NO_PULSE)] * 6 + [(30, MILD_AT_REST)]
        run(EmergencyDetector(OLD_HOLD, judge=judge), doubtful)
        self.assertIn(judge.calls[0][0].signal_doubt, ("some", "high"))

    def test_hold_seconds_zero_means_no_delay(self):
        config = DetectorConfig(hold_seconds=0, mild_watch_seconds=0)
        self.assertEqual(alert_times(run(EmergencyDetector(config, judge=Judge()), [(90, MILD_AT_REST)])), [30])


class SilentWatchTests(unittest.TestCase):
    """A little above the resting limit (no forced rule): watched silently, asked once at most."""

    CLIMBING = [(2, resting(121 + 7 * i * 2 / 60)) for i in range(100)]  # 7 BPM a minute, still

    def test_a_little_over_at_rest_is_asked_once_after_2_minutes(self):
        results = run(EmergencyDetector(), [(240, MILD_AT_REST)])
        self.assertEqual(alert_times(results), [120])
        self.assertEqual({d.reason for t, d in results if t < 120}, {"watching_silently"})
        self.assertEqual({d.status for t, d in results if t > 120}, {"alert_open"})  # asked once

    def test_back_in_range_during_the_watch_is_never_asked(self):
        for parts in ([(100, MILD_AT_REST), (120, REST)], [(100, LIGHT), (120, REST)]):
            with self.subTest(movement=parts[0][1]["movement_g"]):
                results = run(EmergencyDetector(judge=Judge("check_now")), parts)
                self.assertEqual(alert_times(results), [])
                self.assertEqual(results[-1][1].reason, "within_range")

    def test_the_watch_length_is_a_setting(self):
        self.assertEqual(alert_times(run(EmergencyDetector(DetectorConfig(mild_watch_seconds=60)),
                                         [(120, MILD_AT_REST)])), [60])
        with self.assertRaises(ValueError):
            DetectorConfig(mild_watch_seconds=-1)

    def test_the_judge_is_asked_again_during_the_watch(self):
        judge = Judge("watch_quietly")
        detector = EmergencyDetector(judge=judge)
        self.assertEqual(alert_times(run(detector, [(22, MILD_AT_REST)])), [])
        self.assertEqual(judge.calls, [])  # not asked before 24 s
        results = run(detector, [(218, MILD_AT_REST)], offset=22)
        self.assertEqual(alert_times(results), [120])
        rounds = [episode[1] for _, episode in judge.calls]
        self.assertEqual(sorted(set(rounds)), [0, 1, 2, 3, 4])  # from 24, 44, 64, 84, 104 s
        self.assertIn("silent watching", detector.judgement.reason)

    def test_check_now_without_worsening_keeps_watching(self):
        detector = EmergencyDetector(judge=Judge("check_now", explained_by="worsening"))
        results = run(detector, [(240, MILD_AT_REST)])
        self.assertEqual(alert_times(results), [120])
        self.assertIn("silent watching", detector.judgement.reason)

    def test_getting_worse_and_the_model_says_check_now_is_asked_earlier(self):
        detector = EmergencyDetector(judge=Judge("check_now", explained_by="worsening"))
        alerts = alert_times(run(detector, self.CLIMBING))
        self.assertEqual(len(alerts), 1)
        self.assertLess(alerts[0], 120)
        self.assertGreaterEqual(alerts[0], 30)  # never before the usual 30 s
        self.assertEqual((detector.judgement.source, detector.judgement.explained_by), ("llm", "worsening"))
        self.assertIn("getting worse", detector.judgement.reason)

    def test_getting_worse_without_the_model_asking_waits_for_the_end(self):
        for judge in (None, Judge("watch_quietly"), Judge(None), Judge(error=True)):
            with self.subTest(judge=judge and (judge.verdict, judge.error)):
                detector = EmergencyDetector(judge=judge)
                self.assertEqual(alert_times(run(detector, self.CLIMBING)), [120])

    def test_forced_cases_are_still_asked_at_30_s(self):
        ramp = [(2, resting(100 + 20 * i * 2 / 60)) for i in range(60)]  # 20 BPM per minute
        spikes = [(10, MILD_AT_REST), (30, REST)] * 2
        cases = {
            "far outside": ([(90, HIGH_AT_REST)], 30),
            "below the lower limit": ([(90, LOW_AT_REST)], 30),
            "3 episodes": ([*spikes, (60, MILD_AT_REST)], 80 + 30),
            "not coming down": ([(120, EXERCISE), (120, resting(139))], 210),
        }
        for reason, (parts, expected) in cases.items():
            with self.subTest(reason=reason):
                detector = EmergencyDetector(judge=Judge("watch_quietly"))
                self.assertEqual(alert_times(run(detector, parts)), [expected])
                self.assertIn(reason, detector.judgement.reason)
        detector = EmergencyDetector(judge=Judge("watch_quietly"))
        results = run(detector, ramp)
        first_abnormal = next(t for t, d in results if d.status == "watching")
        self.assertEqual(alert_times(results), [first_abnormal + 30])
        self.assertIn("rising fast", detector.judgement.reason)

    def test_going_far_outside_during_the_watch_is_asked_at_once(self):
        detector = EmergencyDetector(judge=Judge("watch_quietly"))
        results = run(detector, [(60, MILD_AT_REST), (20, HIGH_AT_REST)])
        self.assertEqual(alert_times(results), [60])
        self.assertIn("far outside", detector.judgement.reason)


class BackgroundJudgeTests(unittest.TestCase):
    def test_answers_later_and_once_per_episode(self):
        release = threading.Event()
        calls = []

        def ask(facts, assistant):
            calls.append(facts)
            release.wait(2)
            return Judgement(facts.state, "watch_quietly", "slow", "llm")

        judge = BackgroundJudge(None, ask)
        self.assertIsNone(judge(facts(), "episode 1"))  # pending: the caller does not wait
        release.set()
        deadline = time.monotonic() + 2
        while judge(facts(), "episode 1") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(judge(facts(), "episode 1").verdict, "watch_quietly")
        self.assertEqual(len(calls), 1)
        judge(facts(), "episode 2")
        deadline = time.monotonic() + 2
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(calls), 2)

    def test_a_crash_in_the_background_means_check_now(self):
        def ask(facts, assistant):
            raise RuntimeError("boom")

        judge = BackgroundJudge(None, ask)
        judge(facts(), 1)
        deadline = time.monotonic() + 2
        while judge(facts(), 1) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(judge(facts(), 1).verdict, "check_now")


if __name__ == "__main__":
    unittest.main()
