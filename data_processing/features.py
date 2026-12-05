"""Turn one 8-second window into numbers for the heart-rate model.

Training and live estimation both use these functions, so they always agree.
All PPG numbers ignore signal amplitude, because sensors use different scales.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from shared.sensor_window import ACC_HZ, PPG_HZ, SensorWindow

BIN_HZ = 1 / 64  # frequency step of both spectra (about 0.94 BPM)
PPG_NFFT = int(PPG_HZ / BIN_HZ)
ACC_NFFT = int(ACC_HZ / BIN_HZ)
BINS = np.arange(int(np.ceil(40 / 60 / BIN_HZ)), int(220 / 60 / BIN_HZ) + 1)
BIN_BPM = BINS * BIN_HZ * 60  # search range: 40 to 220 BPM

_PPG_FILTER = butter(4, [0.5, 4.0], btype="bandpass", fs=PPG_HZ, output="sos")
_ACC_FILTER = butter(4, [0.5, 4.0], btype="bandpass", fs=ACC_HZ, output="sos")

PPG_FEATURES = [
    "ppg_peak1_bpm", "ppg_peak1_share",
    "ppg_peak2_bpm", "ppg_peak2_share",
    "ppg_peak3_bpm", "ppg_peak3_share",
    "ppg_mean_bpm", "ppg_concentration",
]
MOTION_FEATURES = [
    "movement_level",
    "acc_peak1_bpm", "acc_peak1_share",
    "acc_peak2_bpm", "acc_peak2_share",
    "clean_peak1_bpm", "clean_peak1_share",
    "clean_peak2_bpm", "clean_peak2_share",
]
FEATURE_NAMES = PPG_FEATURES + MOTION_FEATURES


def _power(signal: np.ndarray, sos: np.ndarray, nfft: int) -> np.ndarray:
    filtered = sosfiltfilt(sos, signal - signal.mean())
    spectrum = np.fft.rfft(filtered * np.hanning(len(filtered)), nfft)
    return np.abs(spectrum[BINS]) ** 2


def _share(power: np.ndarray) -> np.ndarray:
    total = power.sum()
    return power / total if total > 1e-12 else np.zeros_like(power)


def _peaks(share: np.ndarray, count: int) -> list[float]:
    """[bpm, share, bpm, share, ...] of the strongest peaks, zeros if missing."""
    found, _ = find_peaks(share)
    strongest = found[np.argsort(share[found])[::-1][:count]]
    values: list[float] = []
    for index in strongest:
        values += [float(BIN_BPM[index]), float(share[index])]
    return values + [0.0] * (2 * count - len(values))


def features(ppg: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """ppg: 512 values. acc: 256 rows of x, y, z in g."""
    ppg_share = _share(_power(ppg, _PPG_FILTER, PPG_NFFT))
    top = int(np.argmax(ppg_share))
    ppg_part = _peaks(ppg_share, 3) + [
        float((ppg_share * BIN_BPM).sum()),
        float(ppg_share[max(0, top - 3) : top + 4].sum()),
    ]

    acc_power = sum(_power(acc[:, axis], _ACC_FILTER, ACC_NFFT) for axis in range(3))
    # Remove from the pulse spectrum the frequencies where the wrist is moving.
    highest = acc_power.max()
    keep = 1 - acc_power / highest if highest > 1e-12 else 1.0
    motion_part = (
        [float(np.linalg.norm(acc, axis=1).std())]
        + _peaks(_share(acc_power), 2)
        + _peaks(_share(ppg_share * keep), 2)
    )
    return np.array(ppg_part + motion_part)


def features_from_window(window: SensorWindow) -> np.ndarray:
    acc = np.column_stack([window.acc_x, window.acc_y, window.acc_z])
    return features(np.asarray(window.ppg, dtype=float), acc.astype(float))
