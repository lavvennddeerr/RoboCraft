import json
import unittest
import urllib.error

from ai_agent.approval import ApprovalToken, issue_token, require_token
from ai_agent.models import Contact, Hospital, Location, ToolError, haversine_km, mask_phone
from ai_agent.settings import Settings, parse_contacts, settings_from_env
from ai_agent.tools import (
    DryRunCaller,
    DryRunSmsSender,
    OpenStreetMapFinder,
    SampleHospitalFinder,
    build_call_script,
    build_sms,
    overpass_query,
    parse_overpass,
)
from datetime import datetime, timezone

HERE = Location(32.5556, 35.8469, "simulated")

# Hand-written sample in the Overpass JSON format (NOT a real answer from the service).
SAMPLE = {
    "elements": [
        {"type": "node", "id": 1, "lat": 32.5656, "lon": 35.8469,
         "tags": {"amenity": "hospital", "name": "Far Hospital", "emergency": "yes", "phone": "+96221111111"}},
        {"type": "way", "id": 2, "center": {"lat": 32.5586, "lon": 35.8469},
         "tags": {"amenity": "hospital", "name": "Near Hospital", "name:en": "Near Hospital EN", "contact:phone": "+96222222222"}},
        {"type": "node", "id": 3, "lat": 32.5587, "lon": 35.8470,
         "tags": {"amenity": "hospital", "name": "Near Hospital"}},  # same hospital mapped twice
        {"type": "node", "id": 4, "tags": {"amenity": "hospital", "name": "No position"}},
        {"type": "node", "id": 5, "lat": 32.60, "lon": 35.85, "tags": {"amenity": "hospital", "emergency": "no"}},
    ]
}


class HaversineTests(unittest.TestCase):
    def test_zero_and_known_distance(self):
        self.assertEqual(haversine_km(32.0, 35.0, 32.0, 35.0), 0.0)
        # 0.1 degree of latitude is about 11.1 km
        self.assertAlmostEqual(haversine_km(32.0, 35.0, 32.1, 35.0), 11.12, delta=0.1)


class ModelsTests(unittest.TestCase):
    def test_mask_phone_keeps_only_last_three_digits(self):
        self.assertEqual(mask_phone("+962790000123"), "**********123")
        self.assertNotIn("96279", mask_phone("+962790000123"))

    def test_contact_validation(self):
        Contact("Mother", "+962790000000")
        for name, phone in [("", "+962790000000"), ("A", "0790000000"), ("A", "+96279"), ("A", "+96279abc0000")]:
            with self.subTest(name=name, phone=phone):
                with self.assertRaises(ValueError):
                    Contact(name, phone)

    def test_location_range_and_link(self):
        with self.assertRaises(ValueError):
            Location(95, 0, "manual")
        self.assertIn("openstreetmap.org", HERE.map_link())


class ParseOverpassTests(unittest.TestCase):
    def test_nearest_first_duplicates_and_missing_positions_removed(self):
        names = [h.name for h in parse_overpass(SAMPLE, HERE)]
        # the second mapping of "Near Hospital" and the entry without a position are dropped
        self.assertEqual(names, ["Near Hospital EN", "Far Hospital", "Unnamed hospital"])

    def test_fields_are_read(self):
        by_name = {h.name: h for h in parse_overpass(SAMPLE, HERE)}
        far = by_name["Far Hospital"]
        self.assertEqual(far.phone, "+96221111111")
        self.assertIs(far.emergency, True)
        near = by_name["Near Hospital EN"]  # English name preferred, way centre used, contact:phone used
        self.assertEqual(near.phone, "+96222222222")
        self.assertIsNone(near.emergency)
        self.assertIs(by_name["Unnamed hospital"].emergency, False)
        self.assertAlmostEqual(near.distance_km, 0.33, delta=0.05)

    def test_same_hospital_mapped_twice_is_listed_once(self):
        twice = {"elements": [SAMPLE["elements"][1], {**SAMPLE["elements"][2], "tags": {"name": "Near Hospital EN"}}]}
        self.assertEqual(len(parse_overpass(twice, HERE)), 1)

    def test_two_different_hospitals_close_together_are_both_kept(self):
        pair = {"elements": [
            {"type": "node", "id": 1, "lat": 32.5586, "lon": 35.8469, "tags": {"name": "Hospital One"}},
            {"type": "node", "id": 2, "lat": 32.5587, "lon": 35.8470, "tags": {"name": "Hospital Two"}},
        ]}
        self.assertEqual(len(parse_overpass(pair, HERE)), 2)

    def test_bad_answers_raise(self):
        for bad in ({}, {"elements": "x"}, [], None):
            with self.subTest(bad=bad):
                with self.assertRaises(ToolError):
                    parse_overpass(bad, HERE)

    def test_query_uses_metres_and_hospital_tag(self):
        query = overpass_query(HERE, 5)
        self.assertIn("around:5000,32.5556,35.8469", query)
        self.assertIn('"amenity"="hospital"', query)
        self.assertTrue(query.startswith("[out:json]"))


class FinderTests(unittest.TestCase):
    def test_widens_the_radius_until_something_is_found(self):
        radii_asked = []

        def download(url, query, timeout):
            radii_asked.append(query.split("around:")[1].split(",")[0])
            return json.dumps({"elements": []} if len(radii_asked) < 2 else SAMPLE).encode()

        finder = OpenStreetMapFinder(download=download)
        hospitals = finder.find(HERE, limit=2)
        self.assertEqual(radii_asked, ["5000", "15000"])
        self.assertEqual(len(hospitals), 2)

    def test_falls_back_to_the_second_server(self):
        urls = []

        def download(url, query, timeout):
            urls.append(url)
            if len(urls) == 1:
                raise urllib.error.URLError("down")
            return json.dumps(SAMPLE).encode()

        self.assertTrue(OpenStreetMapFinder(download=download).find(HERE))
        self.assertEqual(len(set(urls)), 2)

    def test_everything_failing_raises_a_tool_error_without_details_of_the_request(self):
        def download(url, query, timeout):
            raise TimeoutError()

        with self.assertRaises(ToolError) as context:
            OpenStreetMapFinder(download=download).find(HERE)
        self.assertIn("TimeoutError", str(context.exception))

    def test_nothing_found_anywhere_raises(self):
        finder = OpenStreetMapFinder(download=lambda u, q, t: b'{"elements": []}')
        with self.assertRaises(ToolError):
            finder.find(HERE)

    def test_invalid_json_is_a_failure_not_a_crash(self):
        finder = OpenStreetMapFinder(download=lambda u, q, t: b"<html>busy</html>")
        with self.assertRaises(ToolError):
            finder.find(HERE)

    def test_sample_finder_is_clearly_fake(self):
        hospitals = SampleHospitalFinder().find(HERE)
        self.assertTrue(all("fake" in h.name and h.source == "sample" for h in hospitals))
        self.assertEqual(hospitals, sorted(hospitals, key=lambda h: h.distance_km))


class ApprovalTokenTests(unittest.TestCase):
    hospital = Hospital("H", 1.0, 1.0, 1.0)
    other = Hospital("Other", 2.0, 2.0, 2.0)

    def test_token_for_the_same_hospital_is_accepted(self):
        require_token(issue_token(self.hospital, datetime.now(timezone.utc)), self.hospital)

    def test_no_token_is_refused(self):
        for bad in (None, "approved", True, object()):
            with self.subTest(bad=bad):
                with self.assertRaises(ToolError):
                    require_token(bad, self.hospital)

    def test_forged_token_is_refused(self):
        forged = ApprovalToken(self.hospital, datetime.now(timezone.utc), _issuer=object())
        with self.assertRaises(ToolError):
            require_token(forged, self.hospital)

    def test_token_for_another_hospital_is_refused(self):
        token = issue_token(self.other, datetime.now(timezone.utc))
        with self.assertRaises(ToolError):
            require_token(token, self.hospital)


class DryRunToolTests(unittest.TestCase):
    def test_dry_run_sms_keeps_messages_and_sends_nothing(self):
        sender = DryRunSmsSender()
        sender.send(Contact("A", "+962790000000"), "hello")
        self.assertEqual(sender.sent[0][1], "hello")

    def test_dry_run_caller_still_checks_the_token(self):
        hospital = Hospital("H", 1.0, 1.0, 1.0)
        caller = DryRunCaller()
        with self.assertRaises(ToolError):
            caller.call(hospital, "script", None)
        self.assertEqual(caller.calls, [])
        caller.call(hospital, "script", issue_token(hospital, datetime.now(timezone.utc)))
        self.assertEqual(len(caller.calls), 1)

    def test_message_texts_say_test_and_hold_no_phone_number(self):
        sms = build_sms("Huda", "heart rate about 150 BPM at rest", "2026-12-08 10:00 UTC", HERE, test=True)
        self.assertIn("TEST", sms)
        self.assertIn("openstreetmap.org", sms)
        script = build_call_script("Huda", "x", HERE, Hospital("H", 1.0, 1.0, 1.0), test=True)
        self.assertIn("test message", script)
        self.assertNotIn("TEST", build_sms("Huda", "x", "t", HERE, test=False))


class SettingsTests(unittest.TestCase):
    def test_defaults_are_safe_and_simulated(self):
        settings = settings_from_env({})
        self.assertEqual(settings.contacts, ())
        self.assertEqual(settings.location.source, "simulated")

    def test_contacts_are_parsed(self):
        contacts = parse_contacts("Mother:+962790000000, Best friend:+962780000000")
        self.assertEqual([c.name for c in contacts], ["Mother", "Best friend"])

    def test_bad_contacts_are_rejected_without_echoing_the_number(self):
        for text in ("Mother 0790000000", "Mother:0790000000"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as context:
                    parse_contacts(text)
                self.assertNotIn("0790000000", str(context.exception))

    def test_environment_values_are_used(self):
        settings = settings_from_env(
            {"WEARER_NAME": "Huda", "CONTACTS": "Mother:+962790000000", "LOCATION_LAT": "31.95",
             "LOCATION_LON": "35.91", "COUNTDOWN_SECONDS": "20", "APPROVAL_SECONDS": "45"}
        )
        self.assertEqual((settings.wearer_name, settings.location.lat, settings.countdown_seconds), ("Huda", 31.95, 20.0))

    def test_unreasonable_timers_are_rejected(self):
        for bad in ({"COUNTDOWN_SECONDS": "1"}, {"APPROVAL_SECONDS": "100000"}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    settings_from_env(bad)
        Settings()  # defaults are valid

class PatientProfileSettingsTests(unittest.TestCase):
    def test_default_patient_profile_in_settings(self):
        settings = settings_from_env({})
        self.assertEqual(settings.patient_profile.label, "default")
        self.assertEqual(
            (settings.patient_profile.rest_min_bpm, settings.patient_profile.rest_max_bpm),
            (40.0, 120.0),
        )
        self.assertIsNone(settings.patient_profile.persist_seconds)

    def test_custom_patient_profile_from_env(self):
        settings = settings_from_env(
            {
                "PATIENT_PROFILE_LABEL": "cardiac_monitored",
                "PATIENT_REST_MIN_BPM": "50",
                "PATIENT_REST_MAX_BPM": "140",
                "PATIENT_PERSIST_SECONDS": "20",
            }
        )
        profile = settings.patient_profile
        self.assertEqual(profile.label, "cardiac_monitored")
        self.assertEqual((profile.rest_min_bpm, profile.rest_max_bpm), (50.0, 140.0))
        self.assertEqual(profile.persist_seconds, 20.0)

if __name__ == "__main__":
    unittest.main()
