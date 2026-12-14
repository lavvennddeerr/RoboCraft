"""Estimate heart rate for one window with the saved model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from data_processing import peak_check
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
        """The model alone, from a feature row that was already computed (see features.py).
        It only outputs about 53-170 BPM: use window_heart_rate for a whole window."""
        return float(self.model.predict(np.asarray(values, dtype=float)[None, :])[0])

    def estimate(self, window: SensorWindow) -> float:
        """Heart rate in BPM. It does NOT say whether the signal can be trusted."""
        return window_heart_rate(self, window, features_from_window(window))


def window_heart_rate(estimator, window: SensorWindow, values: np.ndarray) -> float:
    """The model's estimate, replaced by the PPG's own peak only when that peak is clear and
    outside what the model learned (see peak_check.py). The estimator needs estimate_features."""
    model_bpm = estimator.estimate_features(values)
    acc = np.column_stack([window.acc_x, window.acc_y, window.acc_z])
    return peak_check.corrected(model_bpm, np.asarray(window.ppg, dtype=float), acc)
