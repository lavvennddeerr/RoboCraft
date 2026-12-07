"""Measure how often the danger detector raises a FALSE alarm on real recordings.

Run from the project folder (train the heart-rate model first):
    python -m ai_agent.evaluate_detector "path/to/PPG_FieldStudy"

What this can and cannot show
- PPG-DaLiA people did ordinary activities. Nobody had an emergency. So every alert below is a
  false alarm, and a lower number is better.
- It CANNOT show that the detector catches a real emergency. There is no real emergency data.
  That part is only tested with generated signals (python -m ai_agent.detector).

How the numbers are produced
- Heart-rate estimates for S1-S14 come from a model that never saw that participant.
- Every choice is made from S1-S14 only. S15 is printed last, for reporting. Do not change a
  setting after looking at it.
- The detector gets the same inputs as live use: pulse estimate, movement, signal clarity.
  The dataset's ECG reference and activity labels are used only to explain the results.
"""

from __future__ import annotations

import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ai_agent.detector import DetectorConfig, EmergencyDetector, Reading
from data_processing.hr_estimator import HeartRateEstimator
from data_processing.preprocessing import VARIANTS, prepare_training
from data_processing.replay import SHIFT_SECONDS
from data_processing.signal_quality import (
    CONCENTRATION_INDEX,
    MOVEMENT_INDEX,
    QualityLimits,
)
from data_processing.train_hr_model import HOLD_OUT, cache_key, find_files, fit, load_tables

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
# Names follow the protocol order in the PPG-DaLiA paper (0 = transient periods between
# activities). The paper does not print the numbers, so confirm them in readme.pdf of the dataset.
ACTIVITY_NAMES = {
    0: "transient", 1: "sitting", 2: "stairs", 3: "table soccer", 4: "cycling",
    5: "driving", 6: "lunch break", 7: "walking", 8: "working",
}
CLARITY_STEPS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
PERSIST_STEPS = [0, 10, 30, 60, 120, 300]
DEFAULT = DetectorConfig()


def activity_name(number: int) -> str:
    return f"{number} {ACTIVITY_NAMES.get(number, '?')}"


def out_of_fold(tables, development, preparation, cache_file: Path) -> dict[str, np.ndarray]:
    """Pulse estimates for each of S1-S14 from a model trained on the other 13."""
    if cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as saved:
                found = {name: saved[name] for name in development}
            if all(len(found[n]) == len(tables[n][1]) for n in development):
                print(f"using saved estimates: {cache_file.name}")
                return found
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            print("saved estimates could not be read, computing them again")
    estimates = {}
    for subject in development:
        others = [n for n in development if n != subject]
        X, y, weights = prepare_training(tables, others, **VARIANTS[preparation])
        estimates[subject] = fit(X, y, weights).predict(tables[subject][0])
        print(f"estimated {subject} with a model that never saw it", flush=True)
    try:
        temporary = cache_file.with_name(cache_file.stem + "_tmp.npz")
        np.savez(temporary, **estimates)
        temporary.replace(cache_file)
    except OSError:
        print("could not save the estimates file (continuing without it)")
    return estimates


def replay(X: np.ndarray, estimates: np.ndarray, config: DetectorConfig) -> list[int]:
    """Window numbers where the detector alerts. Each alert is dismissed at once, like a user
    saying "I'm fine", so the detector goes quiet for its cool-down and can alert again later."""
    detector = EmergencyDetector(config)
    alerts = []
    for index in range(len(estimates)):
        reading = Reading(
            time=START + timedelta(seconds=index * SHIFT_SECONDS),
            hr_bpm=float(estimates[index]),
            movement_g=float(X[index, MOVEMENT_INDEX]),
            concentration=float(X[index, CONCENTRATION_INDEX]),
        )
        if detector.update(reading).status == "alert":
            alerts.append(index)
            detector.dismiss()
    return alerts


def variant_table(title, configs, tables, estimates, subjects) -> dict[str, dict[str, list[int]]]:
    hours = sum(len(tables[s][1]) for s in subjects) * SHIFT_SECONDS / 3600
    print(f"\n{title}  ({len(subjects)} people, {hours:.1f} hours)")
    print(f"{'':44}{'alerts':>8}{'per hour':>10}{'people with 1+':>16}")
    found: dict[str, dict[str, list[int]]] = {}
    for label, config in configs:
        per_subject = {s: replay(tables[s][0], estimates[s], config) for s in subjects}
        total = sum(len(a) for a in per_subject.values())
        affected = sum(1 for a in per_subject.values() if a)
        print(
            f"{label:44}{total:>8}{total / hours:>10.2f}"
            f"{str(affected) + '/' + str(len(subjects)):>16}"
        )
        found[label] = per_subject
    return found


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m ai_agent.evaluate_detector "path/to/PPG_FieldStudy"')
    root = Path(sys.argv[1])
    files = find_files(root)
    development = [name for name in files if name != HOLD_OUT]
    if HOLD_OUT not in files or len(development) < 3:
        sys.exit(f"Need {HOLD_OUT} and at least 3 other subject files; found {list(files)}")

    tables, _ = load_tables(files, root / f"hr_features_{cache_key()}.npz")
    estimator = HeartRateEstimator()
    preparation = estimator.preparation
    estimates = out_of_fold(
        tables, development, preparation, root / f"hr_estimates_{cache_key()}_{preparation}.npz"
    )

    X_dev = np.concatenate([tables[s][0] for s in development])
    y_dev = np.concatenate([tables[s][1] for s in development])
    a_dev = np.concatenate([tables[s][2] for s in development])
    e_dev = np.concatenate([estimates[s] for s in development])
    error = np.abs(e_dev - y_dev)
    movement = X_dev[:, MOVEMENT_INDEX]
    clarity = X_dev[:, CONCENTRATION_INDEX]
    limits = QualityLimits()

    print(f"\n== 1. Is the signal-clarity check sensible? (S1-S14, unseen people) ==")
    print(f"Pulse error with no check at all: average {error.mean():.2f} BPM, "
          f"{100 * (error > 10).mean():.1f}% of windows off by more than 10 BPM.")
    print(f"{'clarity limit':>14}{'rejected':>10}{'error if kept':>15}{'>10 off, kept':>15}"
          f"{'error if rejected':>19}")
    for limit in CLARITY_STEPS:
        rejected = clarity < limit
        kept_error = error[~rejected]
        rejected_text = f"{error[rejected].mean():>19.2f}" if rejected.any() else f"{'-':>19}"
        print(
            f"{limit:>14.2f}{100 * rejected.mean():>9.1f}%{kept_error.mean():>15.2f}"
            f"{100 * (kept_error > 10).mean():>14.1f}%{rejected_text}"
        )
    print(f"(the detector's starting limit is {limits.min_concentration:.2f})")

    print("\n== 2. What does 'at rest' look like in real data? (S1-S14) ==")
    print(f"{'activity':16}{'windows':>9}{'median movement':>17}{'at rest':>9}"
          f"{'clear pulse':>13}{'real pulse >120':>17}")
    for number in np.unique(a_dev):
        mask = a_dev == number
        print(
            f"{activity_name(int(number)):16}{int(mask.sum()):>9}"
            f"{np.median(movement[mask]):>14.3f} g"
            f"{100 * (movement[mask] < limits.rest_movement_g).mean():>8.0f}%"
            f"{100 * (clarity[mask] >= limits.min_concentration).mean():>12.0f}%"
            f"{100 * (y_dev[mask] > DEFAULT.high_hr_bpm).mean():>16.1f}%"
        )
    print(f"(at rest = movement below {limits.rest_movement_g:.2f} g; "
          f"'real pulse' = ECG reference, used here only to explain)")

    no_checks = DetectorConfig(persist_seconds=0, require_rest=False, require_quality=False)
    rest_only = DetectorConfig(persist_seconds=0, require_quality=False)
    with_quality = DetectorConfig(persist_seconds=0)
    configs = [
        ("A  one estimate, no checks", no_checks),
        ("B  + only when the wrist is at rest", rest_only),
        ("C  + signal-clarity check", with_quality),
        (f"D  + must last {DEFAULT.persist_seconds:.0f} s (the detector)", DEFAULT),
    ]
    print("\n== 3. False alarms (every alert here is false: nobody had an emergency) ==")
    variant_table("Adding one protection at a time, S1-S14", configs, tables, estimates, development)

    sweep = [
        (f"persist {seconds:>3} s", DetectorConfig(persist_seconds=seconds))
        for seconds in PERSIST_STEPS
    ]
    variant_table("Full detector, changing how long the pulse must stay abnormal, S1-S14",
                  sweep, tables, estimates, development)
    print("A longer wait means fewer false alarms but a later alert for a real emergency.")

    alerts = {s: replay(tables[s][0], estimates[s], DEFAULT) for s in development}
    print(f"\n== 4. Where do the detector's remaining alerts come from? (S1-S14) ==")
    rows: dict[int, list[int]] = {}
    for subject, indices in alerts.items():
        for index in indices:
            activity = int(tables[subject][2][index])
            reference = tables[subject][1][index]
            agrees = reference > DEFAULT.high_hr_bpm or reference < DEFAULT.low_hr_bpm
            rows.setdefault(activity, [0, 0])
            rows[activity][0] += 1
            rows[activity][1] += int(agrees)
    if rows:
        print(f"{'activity':16}{'alerts':>8}{'ECG also outside range':>26}")
        for activity, (count, agreed) in sorted(rows.items(), key=lambda item: -item[1][0]):
            print(f"{activity_name(activity):16}{count:>8}{agreed:>26}")
        print("'ECG also outside range' = the pulse really was fast/slow, so the estimate was right\n"
              "but the person was healthy (for example cycling). The rest are estimate errors.")
    else:
        print("no alerts")

    print(f"\n== 5. {HOLD_OUT}, never used for any choice (report these, do not tune on them) ==")
    estimates[HOLD_OUT] = estimator.model.predict(tables[HOLD_OUT][0])
    variant_table(f"Adding one protection at a time, {HOLD_OUT}", configs, tables, estimates, [HOLD_OUT])

    print("\nNot measured: whether a real emergency is caught. Only generated signals test that.")


if __name__ == "__main__":
    main()
