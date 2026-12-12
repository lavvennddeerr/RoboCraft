import json
import unittest
from datetime import datetime, timezone

from ai_agent.llm import LLMConfig, TriageAssistant
from ai_agent.models import AlertInfo, Hospital, Location


ALERT = AlertInfo(
    datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc),
    152,
    30,
    safe_range=(60, 90),
    baseline_kind="calibrated",
    trend_bpm=(82, 91, 112, 140, 152),
)
HOSPITAL = Hospital("Test Hospital", 32.56, 35.85, 1.0, emergency=True)
LOCATION = Location(31.95, 35.91, "browser_gps")


def config(provider="openai", base_url="http://127.0.0.1:8000/v1"):
    return LLMConfig(
        provider=provider,
        api_key="local-test-key",
        model="test-model",
        base_url=base_url,
        timeout_seconds=0.25,
    )


def openai_reply(content):
    return json.dumps(
        {"choices": [{"message": {"content": json.dumps(content)}}]}
    ).encode()


class TriageAssistantTests(unittest.TestCase):
    def test_missing_key_uses_deterministic_text_without_calling_transport(self):
        calls = []
        assistant = TriageAssistant(
            LLMConfig(model="test-model", base_url="http://127.0.0.1:8000/v1"),
            lambda *args: calls.append(args),
        )

        result = assistant.contextualize_alert(ALERT)

        self.assertEqual(result.source, "fallback")
        self.assertIn("personal resting range 60-90 BPM", result.text)
        self.assertEqual(calls, [])

    def test_remote_endpoint_is_rejected_before_health_data_is_sent(self):
        calls = []
        assistant = TriageAssistant(
            config(base_url="https://api.example.com/v1"),
            lambda *args: calls.append(args),
        )

        result = assistant.contextualize_alert(ALERT)

        self.assertEqual(result.source, "fallback")
        self.assertIn("loopback-only", result.warning)
        self.assertEqual(calls, [])

    def test_malformed_endpoint_falls_back_instead_of_failing_startup(self):
        assistant = TriageAssistant(
            config(base_url="http://[invalid"),
            lambda *_args: self.fail("unexpected call"),
        )

        result = assistant.contextualize_alert(ALERT)

        self.assertEqual(result.source, "fallback")
        self.assertIn("LLM_BASE_URL is invalid", result.warning)

    def test_openai_compatible_request_uses_structured_json_and_returns_check_in(self):
        requests = []

        def transport(url, payload, headers, timeout):
            requests.append((url, payload, headers, timeout))
            return openai_reply({"message": "Your heart rate is outside your usual range."})

        assistant = TriageAssistant(config(), transport)
        result = assistant.contextualize_alert(ALERT)

        self.assertEqual(result.source, "local model")
        self.assertIn("outside your usual range", result.text)
        self.assertEqual(requests[0][0], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(requests[0][1]["response_format"], {"type": "json_object"})
        self.assertEqual(requests[0][3], 0.25)

    def test_gemini_compatible_request_parses_structured_response(self):
        requests = []

        def transport(url, payload, headers, timeout):
            requests.append((url, payload))
            body = {"summary": "The wearer may need a timely check-in."}
            return json.dumps(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": json.dumps(body)}]}}
                    ]
                }
            ).encode()

        assistant = TriageAssistant(
            config("gemini", "http://localhost:8000/v1beta"), transport
        )
        result = assistant.briefing(ALERT, LOCATION, HOSPITAL, "contacts")

        self.assertIn("The wearer may need a timely check-in.", result.text)
        self.assertIn("/models/test-model:generateContent?key=local-test-key", requests[0][0])
        self.assertEqual(
            requests[0][1]["generationConfig"]["responseMimeType"], "application/json"
        )
        self.assertIn("31.95", requests[0][1]["contents"][0]["parts"][0]["text"])

    def test_symptom_response_always_escalates_without_model_call(self):
        calls = []
        assistant = TriageAssistant(config(), lambda *args: calls.append(args))

        result = assistant.interpret_response("I feel dizzy and short of breath", ALERT)

        self.assertEqual(result.intent, "need_help")
        self.assertEqual(result.source, "safety rule")
        self.assertEqual(calls, [])

    def test_unclear_text_cannot_be_dismissed_by_model(self):
        assistant = TriageAssistant(
            config(), lambda *args: openai_reply(
                {"intent": "dismiss", "reason": "fine"}
            )
        )

        result = assistant.interpret_response("maybe, not sure", ALERT)

        self.assertEqual(result.intent, "need_help")
        self.assertEqual(result.source, "safety rule")

    def test_without_the_model_only_a_clear_fine_reply_is_dismissed(self):
        assistant = TriageAssistant(LLMConfig(), lambda *args: self.fail("unexpected call"))

        result = assistant.interpret_response("I'm fine, I just ran up the stairs", ALERT)
        self.assertEqual((result.intent, result.source), ("dismiss", "clear reply rule"))

        result = assistant.interpret_response("I just ran up the stairs", ALERT)
        self.assertEqual((result.intent, result.source), ("need_help", "deterministic fallback"))

    def test_timeout_falls_back_and_is_reported_in_status(self):
        def timeout(*_args):
            raise TimeoutError()

        assistant = TriageAssistant(config(), timeout)
        result = assistant.contextualize_alert(ALERT)

        self.assertEqual(result.source, "fallback")
        self.assertIn("TimeoutError", result.warning)
        self.assertFalse(assistant.status()["enabled"])
        self.assertEqual(assistant.status()["mode"], "deterministic fallback")

    def test_briefing_includes_coordinates_hospital_and_heart_rate_timeline(self):
        requests = []

        def transport(_url, payload, _headers, _timeout):
            requests.append(payload)
            return openai_reply({"summary": "A persistent resting alert needs review."})

        assistant = TriageAssistant(config(), transport)
        result = assistant.briefing(
            ALERT, LOCATION, HOSPITAL, "approval", wearer_status="requested help"
        )
        prompt = json.loads(requests[0]["messages"][1]["content"])

        self.assertEqual(prompt["location"]["source"], "browser_gps")
        self.assertEqual(prompt["nearest_hospital"], "Test Hospital, 1.00 km away")
        self.assertEqual(prompt["trend_bpm"], list(ALERT.trend_bpm))
        self.assertIn("31.95000, 35.91000", result.text)
        self.assertIn("Test Hospital", result.text)
        self.assertIn("82 → 91 → 112 → 140 → 152", result.text)
        self.assertIn("Personal resting range: 60–90 BPM", result.text)


# Typed replies, with and without the local model. Shared with tests/test_llm_live.py.
CLEARLY_FINE = (
    "I'm fine",
    "I'm fine, I just climbed the stairs",
    "I am okay, the watch was loose",
    "All good, thanks",
    "أنا بخير",
    "أنا بخير، صعدت الدرج للتو",
    "انا منيح والحمدلله",
    "أنا تمام، قراءة خاطئة",
)
NOT_CLEARLY_FINE = (  # symptom, negation, doubt, question, a request, or no "I'm fine" at all
    "I'm fine but my heart is racing",
    "I'm fine, just a bit tired",
    "I think I'm fine",
    "I'm fine?",
    "I'm not fine",
    "I'm fine, call my mom",
    "I don't feel fine",
    "أنا بخير بس قلبي يدق بسرعة",
    "أنا بخير لكن تعبان شوي",
    "يمكن أنا بخير",
    "أنا بخير؟",
    "مش بخير",
    "انا مش منيح",
    "أنا بخير، اتصلوا بأمي",
    "لا أعرف",
)
NO_FINE_PHRASE = (  # no "I'm fine": the cancel buttons are the way to dismiss
    "كنت أتمرن",
    "قراءة خاطئة، الساعة كانت مرتخية",
    "I was exercising",
    "I just ran up the stairs",
)


class TypedReplyTests(unittest.TestCase):
    """Only a plain "I'm fine" dismisses, with or without the model; everything else asks for help."""

    def assistant(self, answer):
        calls = []

        def transport(*args):
            calls.append(args)
            return openai_reply(answer)

        return TriageAssistant(config(), transport), calls

    def test_a_clear_fine_reply_dismisses_even_if_the_model_would_escalate(self):
        for text in CLEARLY_FINE:
            with self.subTest(text=text):
                assistant, calls = self.assistant({"intent": "need_help", "reason": "uncertain"})
                result = assistant.interpret_response(text, ALERT)
                self.assertEqual((result.intent, result.source), ("dismiss", "clear reply rule"))
                self.assertEqual(calls, [])  # decided by the rule, nothing sent to the model

    def test_symptom_negation_doubt_or_question_is_never_dismissed(self):
        for text in NOT_CLEARLY_FINE:
            for answer in ({"intent": "dismiss", "reason": "fine"},
                           {"intent": "need_help", "reason": "uncertain"}):
                with self.subTest(text=text, model=answer["intent"]):
                    assistant, _ = self.assistant(answer)
                    self.assertEqual(assistant.interpret_response(text, ALERT).intent, "need_help")

    def test_replies_without_a_fine_phrase_still_go_to_the_model_and_ask_for_help(self):
        for text in NO_FINE_PHRASE:
            with self.subTest(text=text):
                escalating, calls = self.assistant({"intent": "need_help", "reason": "uncertain"})
                result = escalating.interpret_response(text, ALERT)
                self.assertEqual((result.intent, result.source), ("need_help", "local model"))
                self.assertEqual(len(calls), 1)
                dismissing, _ = self.assistant({"intent": "dismiss", "reason": "exercise"})
                result = dismissing.interpret_response(text, ALERT)
                self.assertEqual((result.intent, result.source), ("need_help", "safety rule"))

    def test_a_clear_fine_reply_is_dismissed_even_if_the_model_is_down(self):
        def down(*_args):
            raise TimeoutError()

        result = TriageAssistant(config(), down).interpret_response("أنا بخير", ALERT)
        self.assertEqual((result.intent, result.source), ("dismiss", "clear reply rule"))

    def test_without_the_model_the_same_strict_rule_decides(self):
        assistant = TriageAssistant(LLMConfig(), lambda *args: self.fail("unexpected call"))
        for text in CLEARLY_FINE:
            with self.subTest(text=text):
                result = assistant.interpret_response(text, ALERT)
                self.assertEqual((result.intent, result.source), ("dismiss", "clear reply rule"))
        for text in NOT_CLEARLY_FINE + NO_FINE_PHRASE:
            with self.subTest(text=text):
                result = assistant.interpret_response(text, ALERT)
                self.assertEqual(result.intent, "need_help")
                self.assertIn(result.source, ("deterministic fallback", "safety rule"))

    def test_an_invalid_model_answer_never_dismisses(self):
        for text in NO_FINE_PHRASE:
            with self.subTest(text=text):
                assistant, _ = self.assistant({"intent": "maybe", "reason": "?"})
                result = assistant.interpret_response(text, ALERT)
                self.assertEqual((result.intent, result.source), ("need_help", "deterministic fallback"))


if __name__ == "__main__":
    unittest.main()
