"""The typed-reply rules with the real local model. Skipped unless LLM_LIVE_TEST=1.

Needs Ollama running with the model from .env, for example:
    LLM_LIVE_TEST=1 python -m unittest tests.test_llm_live -v
"""
import os
import unittest
from dataclasses import replace
from unittest import mock

from ai_agent.context import final_judgement, judge_with_llm
from ai_agent.llm import TriageAssistant
from ai_agent.settings import load_settings
from tests.test_context import facts
from tests.test_llm import ALERT, CLEARLY_FINE, NO_FINE_PHRASE, NOT_CLEARLY_FINE


@unittest.skipUnless(os.environ.get("LLM_LIVE_TEST") == "1", "set LLM_LIVE_TEST=1 to use the real model")
class RealModelTypedReplyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # load_settings() copies .env into os.environ. Put the environment back afterwards, so
        # the tests that run later do not find the real model switched on. A class cleanup runs
        # even when setUpClass skips or fails, so nothing can leak.
        environment = mock.patch.dict(os.environ)
        environment.start()
        cls.addClassCleanup(environment.stop)
        load_settings()  # the LLM_* settings from .env
        cls.assistant = TriageAssistant.from_env()
        if not cls.assistant.enabled:
            raise unittest.SkipTest("the local model is not configured in .env")

    def test_clear_fine_replies_are_dismissed(self):
        for text in CLEARLY_FINE:
            with self.subTest(text=text):
                result = self.assistant.interpret_response(text, ALERT)
                self.assertEqual((result.intent, result.source), ("dismiss", "clear reply rule"))

    def test_symptom_negation_doubt_or_question_asks_for_help(self):
        for text in NOT_CLEARLY_FINE:
            with self.subTest(text=text):
                result = self.assistant.interpret_response(text, ALERT)
                self.assertEqual(result.intent, "need_help", result)

    def test_replies_without_a_fine_phrase_go_to_the_model_and_ask_for_help(self):
        for text in NO_FINE_PHRASE:
            with self.subTest(text=text):
                result = self.assistant.interpret_response(text, ALERT)
                self.assertEqual(result.intent, "need_help", result)
                self.assertIn(result.source, ("local model", "safety rule"), result)
                self.assertIsNone(result.warning, result)  # the model really answered

    def test_the_model_reads_the_situation_and_answers_validly(self):
        mild = ("worsening", "steady")  # a little over at rest: "is it getting worse?"
        cases = (
            (facts(state="light_movement", outside_by_bpm=10, rising_bpm_per_min=None,
                   change_in_episode_bpm=1, seconds_outside=40), mild),
            (facts(state="still", outside_by_bpm=8, signal_doubt="high", unclear_share=0.4), mild),
            (facts(state="still", outside_by_bpm=12, rising_bpm_per_min=7, change_in_episode_bpm=10,
                   seconds_outside=60), mild),
            (facts(state="still", hr_bpm=105.0, side="inside", outside_by_bpm=0, rising_bpm_per_min=1,
                   expected_bpm=70.0, gap_bpm=35.0, unexplained_gap=True, seconds_outside=40), mild),
            (facts(state="exercise", hr_bpm=190.0, limits=(50.0, 180.0), outside_by_bpm=10,
                   signal_doubt="high", unclear_share=0.4), ("light_movement", "signal_doubt", "nothing")),
        )
        for situation, explanations in cases:
            with self.subTest(state=situation.state, doubt=situation.signal_doubt):
                judgement = judge_with_llm(situation, self.assistant)
                self.assertEqual(judgement.source, "llm", judgement)  # a valid answer, not a fallback
                self.assertEqual(judgement.state, situation.state, judgement)
                self.assertIn(judgement.verdict, ("watch_quietly", "check_now"))
                self.assertIn(judgement.explained_by, explanations)

    def test_wording_from_the_real_model_passes_the_checks_or_uses_the_template(self):
        from ai_agent.models import Hospital, Location

        for alert in (ALERT, replace(ALERT, hr_bpm=36, safe_range=(40, 120), baseline_kind="normal",
                                     trend_bpm=(52, 45, 40, 36))):
            with self.subTest(hr=alert.hr_bpm):
                checkin = self.assistant.contextualize_alert(alert)
                briefing = self.assistant.briefing(
                    alert, Location(31.95, 35.91, "browser_gps"), Hospital("H", 31.96, 35.92, 1.0), "contacts"
                )
                for result, job in ((checkin, "checkin"), (briefing, "briefing")):
                    status = self.assistant.status()
                    self.assertTrue(status["enabled"], status)  # a rejected sentence is not "model off"
                    self.assertEqual(result.source, status["jobs"][job]["mode"])
                    if result.source == "local model":
                        sentence = result.text.split("\n")[0].removeprefix("TEST ONLY — ")
                        model_part = sentence.split(" Heart rate ")[0]
                        self.assertIsNone(self.assistant._wording_problem(model_part, ""), sentence)

    def test_code_still_overrides_the_real_model(self):
        for situation in (facts(outside_by_bpm=25), facts(rising_bpm_per_min=15), facts(episodes_last_hour=3)):
            with self.subTest(facts=situation):
                judgement = final_judgement(situation, judge_with_llm(situation, self.assistant))
                self.assertEqual((judgement.verdict, judgement.source), ("check_now", "code rule"))
