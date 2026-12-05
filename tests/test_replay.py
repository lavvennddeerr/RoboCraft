import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data_processing.replay import iter_windows

WINDOWS = 5
SECONDS = 8 + 2 * (WINDOWS - 1)


def fake_subject() -> dict:
    """A tiny made-up file with the same layout as PPG-DaLiA."""
    acc = np.zeros((SECONDS * 32, 3))
    acc[:, 0] = np.arange(SECONDS * 32) * 1e-6
    acc[:, 2] = 1.0
    return {
        "signal": {"wrist": {"BVP": np.arange(SECONDS * 64.0).reshape(-1, 1), "ACC": acc}},
        "label": np.array([60.0, 61.0, 62.0, 63.0, 64.0]),
        "activity": np.ones((SECONDS * 4, 1)),
    }


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "fake.pkl"
        self.save(fake_subject())

    def save(self, data):
        with open(self.path, "wb") as file:
            pickle.dump(data, file)

    def test_all_windows_are_marked_replay(self):
        items = list(iter_windows(self.path))
        self.assertEqual(len(items), WINDOWS)
        self.assertTrue(all(item.window.source == "replay" for item in items))

    def test_windows_start_every_two_seconds(self):
        second = list(iter_windows(self.path))[1]
        self.assertEqual(second.window.ppg[0], 128.0)  # 2 s * 64 Hz
        self.assertAlmostEqual(second.window.acc_x[0], 64e-6)  # 2 s * 32 Hz
        self.assertEqual(second.reference_bpm, 61.0)

    def test_start_and_count(self):
        items = list(iter_windows(self.path, start=3, count=10))
        self.assertEqual([item.reference_bpm for item in items], [63.0, 64.0])

    def test_wrong_units_are_rejected(self):
        data = fake_subject()
        data["signal"]["wrist"]["ACC"] = data["signal"]["wrist"]["ACC"] * 64
        self.save(data)
        with self.assertRaises(ValueError):
            list(iter_windows(self.path))

    def test_other_files_are_rejected(self):
        self.save({"hello": 1})
        with self.assertRaises(ValueError):
            list(iter_windows(self.path))


if __name__ == "__main__":
    unittest.main()