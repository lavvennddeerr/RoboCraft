"""Replay recorded PPG-DaLiA data as watch messages (source="replay").

Run from the project folder:
    python -m data_processing.replay "path/to/S1.pkl"
"""

from __future__ import annotations

import pickle
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from data_processing.synthetic import movement_level
from shared.sensor_window import ACC_HZ, ACC_SAMPLES, PPG_HZ, PPG_SAMPLES, SensorWindow

SHIFT_SECONDS = 2  # a new window starts every 2 seconds
ACTIVITY_HZ = 4


@dataclass(frozen=True)
class ReplayWindow:
    window: SensorWindow  # the only part the watch sends
    reference_bpm: float  # from chest ECG: for evaluation ONLY, never give it to the agent
    activity_id: int  # dataset label, for evaluation ONLY


def load_subject(path: str | Path) -> dict:
    """Read one subject file. Only use official dataset files: a pickle can run code."""
    with open(path, "rb") as file:
        data = pickle.load(file, encoding="latin1")
    try:
        wrist = data["signal"]["wrist"]
        subject = {
            "ppg": np.asarray(wrist["BVP"], dtype=float).reshape(-1),
            "acc": np.asarray(wrist["ACC"], dtype=float),
            "bpm": np.asarray(data["label"], dtype=float).reshape(-1),
            "activity": np.asarray(data["activity"]).reshape(-1).astype(int),
        }
    except (KeyError, TypeError) as error:
        raise ValueError("this is not a PPG-DaLiA subject file") from error
    if subject["acc"].ndim != 2 or subject["acc"].shape[1] != 3:
        raise ValueError("accelerometer data must have 3 columns")
    typical = np.median(np.linalg.norm(subject["acc"], axis=1))
    if not 0.5 < typical < 1.5:
        raise ValueError("accelerometer values do not look like units of g")
    return subject


def iter_windows(
    path: str | Path,
    start: int = 0,
    count: int | None = None,
    start_time: datetime | None = None,
) -> Iterator[ReplayWindow]:
    """Yield windows in order. The timestamp is replay time, not recording time."""
    if start < 0:
        raise ValueError("start cannot be negative")
    subject = load_subject(path)
    start_time = start_time or datetime.now(timezone.utc)
    total = len(subject["bpm"])
    end = total if count is None else min(total, start + count)

    for index in range(start, end):
        second = index * SHIFT_SECONDS
        ppg_from = second * PPG_HZ
        acc_from = second * ACC_HZ
        acc = subject["acc"][acc_from : acc_from + ACC_SAMPLES]
        activity = subject["activity"][
            second * ACTIVITY_HZ : (second + 8) * ACTIVITY_HZ
        ]
        yield ReplayWindow(
            window=SensorWindow(
                source="replay",
                timestamp=(start_time + timedelta(seconds=second)).isoformat(),
                ppg=subject["ppg"][ppg_from : ppg_from + PPG_SAMPLES].tolist(),
                acc_x=acc[:, 0].tolist(),
                acc_y=acc[:, 1].tolist(),
                acc_z=acc[:, 2].tolist(),
            ),
            reference_bpm=float(subject["bpm"][index]),
            activity_id=int(np.bincount(activity).argmax()),
        )


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m data_processing.replay "path/to/S1.pkl"')
    for number, item in enumerate(iter_windows(sys.argv[1], count=5)):
        print(
            f"window {number}: source={item.window.source} "
            f"reference={item.reference_bpm:.1f} BPM activity={item.activity_id} "
            f"movement={movement_level(item.window):.3f} g"
        )


if __name__ == "__main__":
    main()