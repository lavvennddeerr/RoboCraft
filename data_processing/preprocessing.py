"""Cleaning and balancing of TRAINING data only.

Test data is never changed: removing hard windows from the test set would make
the score look better without making the system any better.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

JUMP_BPM = 10.0  # a reference BPM this far from its neighbours is treated as an error
NEIGHBOURS = 2  # windows on each side (neighbouring windows share 6 of 8 seconds)
BPM_BIN = 10  # width of a heart-rate group, in BPM
WEIGHT_FLOOR = 0.25
WEIGHT_CEILING = 4.0

# name -> options for prepare_training
VARIANTS = {
    "baseline": {"clean": False, "balance": None},
    "clean": {"clean": True, "balance": None},
    "bal_act": {"clean": False, "balance": "activity"},
    "bal_bpm": {"clean": False, "balance": "bpm"},
    "clean_bal_bpm": {"clean": True, "balance": "bpm"},
}


def label_noise_mask(
    bpm: np.ndarray, jump: float = JUMP_BPM, neighbours: int = NEIGHBOURS
) -> np.ndarray:
    """True = keep. One participant's reference BPM values, in recording order.

    Each value is compared with the median of its neighbours (not itself), so a
    wrong value cannot hide itself, also at the start and end of the recording.
    """
    bpm = np.asarray(bpm, dtype=float)
    if len(bpm) < 2:
        return np.ones(len(bpm), dtype=bool)
    padded = np.pad(bpm, neighbours, mode="constant", constant_values=np.nan)
    around = sliding_window_view(padded, 2 * neighbours + 1)
    around = np.delete(around, neighbours, axis=1)  # remove the window itself
    return np.abs(bpm - np.nanmedian(around, axis=1)) <= jump


def balance_weights(
    groups: np.ndarray, floor: float = WEIGHT_FLOOR, ceiling: float = WEIGHT_CEILING
) -> np.ndarray:
    """Weight each window so rare groups count more. The average weight is 1."""
    groups = np.asarray(groups)
    values, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    raw = len(groups) / (len(values) * counts)  # every group gets the same total weight
    weights = np.clip(raw, floor, ceiling)[inverse]
    return weights * len(weights) / weights.sum()


def prepare_training(
    tables: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    names: list[str],
    clean: bool = False,
    balance: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Features, reference BPM and sample weights (or None) for the training participants.

    tables[name] = (features, reference_bpm, activity_id). The activity id is used
    only to weight training windows. It is never an input of the model, because a
    watch does not know it.
    """
    if balance not in (None, "activity", "bpm"):
        raise ValueError("balance must be None, 'activity' or 'bpm'")
    features, targets, activities = [], [], []
    for name in names:
        X, y, activity = tables[name]
        keep = label_noise_mask(y) if clean else np.ones(len(y), dtype=bool)
        features.append(X[keep])
        targets.append(y[keep])
        activities.append(activity[keep])
    X, y, activity = np.concatenate(features), np.concatenate(targets), np.concatenate(activities)
    if balance is None:
        weights = None
    elif balance == "activity":
        weights = balance_weights(activity)
    else:
        weights = balance_weights(np.floor(y / BPM_BIN).astype(int))
    return X, y, weights
