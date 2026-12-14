"""A second, separate look at the PPG spectrum, for high pulses the heart-rate model cannot output.

The model (trained on PPG-DaLiA) only outputs pulses it saw in training: about 53 to 170 BPM.
The features also search 40-220 BPM only. So a real 200 BPM read about 170, and 220 read about 70.
This check looks at the same PPG window up to 230 BPM and, ONLY when the signal is clear and its
peak lies above what the model learned (over HIGH_EDGE_BPM), the estimator uses that peak instead
of the model. The model is not retrained and the features do not change.

Low pulses are NOT handled here, on purpose. We tried the same check down to 30 BPM and measured
it on PPG-DaLiA (README, "What the watch reads"): below 55 BPM the clear peak was often HALF the
real pulse (a real 70 read as 35), it was wrong in 94-100% of the windows while moving, it was
worse than the model on average even at rest, and the dataset has no real pulse below 42 BPM to
show that it reads a real slow pulse correctly. So a slow pulse below about 50 BPM is not read.

Guards, each checked on PPG-DaLiA (no window became worse):
- clear: most of the spectrum's power sits in one narrow peak (CLEAR_SHARE);
- above the model's range: over HIGH_EDGE_BPM, and at most HIGH_BPM;
- not a harmonic: a high peak with real power at half its frequency is the 2nd harmonic of a
  normal pulse, so it is not used;
- not the wrist's movement: a peak at the accelerometer's main frequency (or its double) while
  the wrist moves is a motion artefact, so it is not used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from shared.sensor_window import ACC_HZ, PPG_HZ

HIGH_EDGE_BPM = 165.0  # at or below this, the model is used as before
HIGH_BPM = 230.0  # the highest pulse this check may report
NEAR_BINS = 8  # +-8 bins (about +-7.5 BPM): the main lobe of an 8 s window
CLEAR_SHARE = 0.60  # share of the power within NEAR_BINS of the peak (0.60 on PPG-DaLiA: 0 worse)
HALF_SHARE = 0.15  # power at half the peak's frequency, relative to the peak: a harmonic
MOVING_G = 0.10
MOTION_BPM = 8.0

BIN_HZ = 1 / 64
_BINS = np.arange(int(25 / 60 / BIN_HZ), int(245 / 60 / BIN_HZ) + 1)  # wider than reported
_BPM = _BINS * BIN_HZ * 60
_PPG_FILTER = butter(4, [0.4, 4.5], btype="bandpass", fs=PPG_HZ, output="sos")
_ACC_FILTER = butter(4, [0.4, 4.5], btype="bandpass", fs=ACC_HZ, output="sos")


@dataclass(frozen=True)
class Peak:
    bpm: float
    share: float  # power within NEAR_BINS of the peak / all power in 25-245 BPM
    half_ratio: float  # power around bpm/2 relative to the peak's power
    acc_bpm: float  # the accelerometer's main frequency, in BPM
    movement_g: float


def _power(signal: np.ndarray, sos: np.ndarray, fs: int) -> np.ndarray:
    filtered = sosfiltfilt(sos, signal - signal.mean())
    spectrum = np.fft.rfft(filtered * np.hanning(len(filtered)), int(fs / BIN_HZ))
    return np.abs(spectrum[_BINS]) ** 2


def look(ppg: np.ndarray, acc: np.ndarray) -> Peak | None:
    """The PPG's strongest peak over 25-245 BPM, with what the guards need. None: no power."""
    power = _power(np.asarray(ppg, dtype=float), _PPG_FILTER, PPG_HZ)
    total = power.sum()
    if not np.isfinite(total) or total <= 1e-12:
        return None
    top = int(np.argmax(power))
    near = power[max(0, top - NEAR_BINS): top + NEAR_BINS + 1].sum()
    half = np.abs(_BPM - _BPM[top] / 2) <= 3
    acc = np.asarray(acc, dtype=float)
    acc_power = sum(_power(acc[:, axis], _ACC_FILTER, ACC_HZ) for axis in range(3))
    return Peak(
        bpm=float(_BPM[top]),
        share=float(near / total),
        half_ratio=float(power[half].sum() / near),
        acc_bpm=float(_BPM[int(np.argmax(acc_power))]),
        movement_g=float(np.linalg.norm(acc, axis=1).std()),
    )


def usable(peak: Peak | None) -> float | None:
    """The peak's BPM when every guard passes, else None (the model's estimate is kept)."""
    if peak is None or not HIGH_EDGE_BPM < peak.bpm <= HIGH_BPM:
        return None
    if peak.share < CLEAR_SHARE:
        return None
    if peak.half_ratio >= HALF_SHARE:
        return None  # the 2nd harmonic of a normal pulse
    if peak.movement_g >= MOVING_G and any(
        abs(peak.bpm - k * peak.acc_bpm) <= MOTION_BPM for k in (1, 2)
    ):
        return None  # the wrist's own rhythm
    return peak.bpm


def corrected(model_bpm: float, ppg: np.ndarray, acc: np.ndarray) -> float:
    """The estimate to use: a clear peak above the model's range, else the model's."""
    bpm = usable(look(ppg, acc))
    return model_bpm if bpm is None else bpm
