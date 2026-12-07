import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from data_processing import train_hr_model
from data_processing.train_hr_model import load_tables, subject_table

WINDOWS = 6
SECONDS = 8 + 2 * (WINDOWS - 1)


def fake_subject(nan_at_second=None) -> dict:
    rng = np.random.default_rng(0)
    ppg = np.sin(np.arange(SECONDS * 64) / 64 * 2 * np.pi * 1.2) + rng.normal(0, 0.1, SECONDS * 64)
    acc = rng.normal(0, 0.01, (SECONDS * 32, 3)) + [0, 0, 1]
    if nan_at_second is not None:
        ppg[int(nan_at_second * 64)] = np.nan
    return {
        "signal": {"wrist": {"BVP": ppg.reshape(-1, 1), "ACC": acc}},
        "label": np.full(WINDOWS, 72.0),
        "activity": np.ones((SECONDS * 4, 1)),
    }


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def save(self, name, data) -> Path:
        path = self.folder / f"{name}.pkl"
        with open(path, "wb") as file:
            pickle.dump(data, file)
        return path

    def test_clean_file_keeps_every_window(self):
        X, y, activity, dropped = subject_table(self.save("S1", fake_subject()))
        self.assertEqual((len(X), len(y), len(activity), dropped), (WINDOWS, WINDOWS, WINDOWS, 0))

    def test_windows_with_missing_values_are_dropped(self):
        # second 3.5 lies inside the first two windows (0-8 s and 2-10 s) only
        path = self.save("S1", fake_subject(nan_at_second=3.5))
        X, y, activity, dropped = subject_table(path)
        self.assertEqual(dropped, 2)
        self.assertEqual(len(X), WINDOWS - 2)
        self.assertTrue(np.isfinite(X).all())

    def test_second_run_uses_saved_features(self):
        files = {"S1": self.save("S1", fake_subject())}
        cache = self.folder / "cache.npz"
        first, dropped = load_tables(files, cache)
        self.assertTrue(cache.exists())
        with mock.patch.object(train_hr_model, "subject_table", side_effect=AssertionError):
            second, _ = load_tables(files, cache)
        np.testing.assert_array_equal(first["S1"][0], second["S1"][0])
        self.assertEqual(dropped, {"S1": 0})

    def test_broken_cache_is_recomputed(self):
        files = {"S1": self.save("S1", fake_subject())}
        cache = self.folder / "cache.npz"
        cache.write_bytes(b"not a zip file")
        tables, _ = load_tables(files, cache)
        self.assertEqual(len(tables["S1"][1]), WINDOWS)


if __name__ == "__main__":
    unittest.main()
