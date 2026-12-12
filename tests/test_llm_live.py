"""The typed-reply rules with the real local model. Skipped unless LLM_LIVE_TEST=1.

Needs Ollama running with the model from .env, for example:
    LLM_LIVE_TEST=1 python -m unittest tests.test_llm_live -v
"""
import os
import unittest

from ai_agent.llm import TriageAssistant
from ai_agent.settings import load_settings
from tests.test_llm import ALERT, CLEARLY_FINE, NO_FINE_PHRASE, NOT_CLEARLY_FINE


@unittest.skipUnless(os.environ.get("LLM_LIVE_TEST") == "1", "set LLM_LIVE_TEST=1 to use the real model")
class RealModelTypedReplyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
