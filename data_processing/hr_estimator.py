"""Estimate heart rate for one window with the saved model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from data_processing.features import FEATURE_NAMES, features_from_window
from shared.sensor_window import SensorWindow

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "hr_model.joblib"


class HeartRateEstimator:
    def __init__(self, path: Path = MODEL_PATH) -> None:
        # Only load our own model file: loading a joblib file can run code.
        saved = joblib.load(path)
        if saved["feature_names"] != FEATURE_NAMES:
            raise ValueError("model was trained with different features; train it again")
        self.model = saved["model"]
        self.preparation = saved.get("preparation", "baseline")

    def estimate_features(self, values: np.ndarray) -> float:
        """Heart rate from a feature row that was already computed (see features.py)."""
        return float(self.model.predict(np.asarray(values, dtype=float)[None, :])[0])

    def estimate(self, window: SensorWindow) -> float:
        """Heart rate in BPM. It does NOT say whether the signal can be trusted."""
        return self.estimate_features(features_from_window(window))
