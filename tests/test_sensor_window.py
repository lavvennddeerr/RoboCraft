import json
import unittest

from data_processing.synthetic import SCENARIOS, make_window, movement_level
from shared.sensor_window import SensorWindow

TIME = "2026-12-05T16:30:00+03:00"


def message(**changes) -> str:
    data = json.loads(make_window(72, 0.01, timestamp=TIME).to_json())
    data.update(changes)
    return json.dumps(data)


class SensorWindowTests(unittest.TestCase):
    def test_round_trip(self):
        window = make_window(72, 0.01, timestamp=TIME)
        self.assertEqual(SensorWindow.from_json(window.to_json()), window)

    def test_every_scenario_builds(self):
        for name, settings in SCENARIOS.items():
            with self.subTest(name):
                self.assertEqual(make_window(**settings).source, "synthetic")

    def test_same_seed_gives_same_data(self):
        self.assertEqual(
            make_window(72, 0.01, seed=3, timestamp=TIME),
            make_window(72, 0.01, seed=3, timestamp=TIME),
        )

    def test_exercise_moves_more_than_rest(self):
        rest = movement_level(make_window(**SCENARIOS["rest"]))
        exercise = movement_level(make_window(**SCENARIOS["exercise"]))
        self.assertGreater(exercise, rest * 5)

    def test_bad_messages_raise_value_error(self):
        bad = {
            "not json": "hello",
            "not an object": "[1, 2]",
            "deeply nested": "[" * 100_000,
            "missing keys": "{}",
            "extra key": message(extra=1),
            "live source": message(source="live"),
            "no time zone": message(timestamp="2026-12-05T16:30:00"),
            "short ppg": message(ppg=[0.0] * 10),
            "text in ppg": message(ppg=["a"] * 512),
            "NaN": message(ppg=[float("nan")] * 512),
            "infinity": message(acc_x=[float("inf")] * 256),
            "huge number": message(acc_y=[10**400] * 256),
        }
        for name, text in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                SensorWindow.from_json(text)


if __name__ == "__main__":
    unittest.main()
