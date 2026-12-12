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

    def test_exercise_can_be_dismissed_by_deterministic_fallback(self):
        assistant = TriageAssistant(LLMConfig(), lambda *args: self.fail("unexpected call"))

        result = assistant.interpret_response("I just ran up the stairs", ALERT)

        self.assertEqual(result.intent, "dismiss")
        self.assertEqual(result.source, "deterministic fallback")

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


if __name__ == "__main__":
    unittest.main()
