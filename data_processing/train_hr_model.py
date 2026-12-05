"""Train and evaluate the heart-rate model on PPG-DaLiA.

Run from the project folder:
    python -m data_processing.train_hr_model "path/to/PPG_FieldStudy"

Every score comes from a participant the model did not see during that training.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from data_processing.features import FEATURE_NAMES, PPG_FEATURES, features
from data_processing.hr_estimator import MODEL_PATH, HeartRateEstimator
from data_processing.replay import ACTIVITY_HZ, SHIFT_SECONDS, load_subject
from data_processing.synthetic import SCENARIOS, make_window
from shared.sensor_window import ACC_HZ, ACC_SAMPLES, PPG_HZ, PPG_SAMPLES

# Never used to train the saved model, so it can be replayed in the demo.
# Fixed before seeing any result.
HOLD_OUT = "S15"


def new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=300,
        early_stopping=False,
        random_state=0,
    )


def subject_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, ECG reference BPM and activity id for every window of one file."""
    subject = load_subject(path)
    rows, activities = [], []
    for index in range(len(subject["bpm"])):
        second = index * SHIFT_SECONDS
        ppg = subject["ppg"][second * PPG_HZ :][:PPG_SAMPLES]
        acc = subject["acc"][second * ACC_HZ :][:ACC_SAMPLES]
        if len(ppg) != PPG_SAMPLES or len(acc) != ACC_SAMPLES:
            raise ValueError(f"{path.name}: recording is shorter than its labels")
        rows.append(features(ppg, acc))
        labels = subject["activity"][second * ACTIVITY_HZ : (second + 8) * ACTIVITY_HZ]
        activities.append(np.bincount(labels).argmax())
    return np.array(rows), subject["bpm"], np.array(activities)


def find_files(root: Path) -> dict[str, Path]:
    found = {p.stem: p for p in root.glob("S*/S*.pkl") if re.fullmatch(r"S\d+", p.stem)}
    return dict(sorted(found.items(), key=lambda item: int(item[0][1:])))


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m data_processing.train_hr_model "path/to/PPG_FieldStudy"')
    files = find_files(Path(sys.argv[1]))
    if HOLD_OUT not in files or len(files) < 3:
        sys.exit(f"Need at least 3 subject files including {HOLD_OUT}; found {list(files)}")

    tables = {}
    for name, path in files.items():
        print(f"reading {name} ...", flush=True)
        tables[name] = subject_table(path)

    def join(names: list[str], part: int) -> np.ndarray:
        return np.concatenate([tables[n][part] for n in names])

    only_ppg = slice(0, len(PPG_FEATURES))
    all_columns = slice(None)
    per_subject, errors_ppg, errors_motion, activities = {}, [], [], []

    print("\nMean absolute error in BPM (lower is better), on the unseen participant")
    print(f"{'subject':8}{'windows':>8}{'peak only':>11}{'PPG only':>10}{'PPG+motion':>12}")
    for name in files:
        others = [n for n in files if n != name]
        X_train, y_train = join(others, 0), join(others, 1)
        X_test, y_test, activity = tables[name]

        error = {}
        for label, columns in (("ppg", only_ppg), ("motion", all_columns)):
            model = new_model().fit(X_train[:, columns], y_train)
            error[label] = np.abs(model.predict(X_test[:, columns]) - y_test)
        peak = np.abs(X_test[:, 0] - y_test)  # no machine learning at all

        per_subject[name] = {
            "windows": len(y_test),
            "peak_only": float(peak.mean()),
            "ppg_only": float(error["ppg"].mean()),
            "ppg_motion": float(error["motion"].mean()),
        }
        row = per_subject[name]
        print(
            f"{name:8}{row['windows']:>8}{row['peak_only']:>11.2f}"
            f"{row['ppg_only']:>10.2f}{row['ppg_motion']:>12.2f}",
            flush=True,
        )
        errors_ppg.append(error["ppg"])
        errors_motion.append(error["motion"])
        activities.append(activity)

    average = {
        key: float(np.mean([row[key] for row in per_subject.values()]))
        for key in ("peak_only", "ppg_only", "ppg_motion")
    }
    print(
        f"{'AVERAGE':16}{average['peak_only']:>11.2f}"
        f"{average['ppg_only']:>10.2f}{average['ppg_motion']:>12.2f}"
    )

    errors_ppg, errors_motion = np.concatenate(errors_ppg), np.concatenate(errors_motion)
    activities = np.concatenate(activities)
    per_activity = {}
    print("\nBy activity id (see the dataset readme for names)")
    print(f"{'id':>3}{'windows':>9}{'PPG only':>10}{'PPG+motion':>12}")
    for number in np.unique(activities):
        mask = activities == number
        row = {
            "windows": int(mask.sum()),
            "ppg_only": float(errors_ppg[mask].mean()),
            "ppg_motion": float(errors_motion[mask].mean()),
        }
        per_activity[int(number)] = row
        print(f"{number:>3}{row['windows']:>9}{row['ppg_only']:>10.2f}{row['ppg_motion']:>12.2f}")

    training = [n for n in files if n != HOLD_OUT]
    final = new_model().fit(join(training, 0), join(training, 1))
    X_hold, y_hold, _ = tables[HOLD_OUT]
    hold_out_error = float(np.abs(final.predict(X_hold) - y_hold).mean())

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {"model": final, "feature_names": FEATURE_NAMES, "trained_on": training},
        MODEL_PATH,
        compress=3,
    )
    report = {
        "dataset": "PPG-DaLiA (CC BY 4.0), doi:10.24432/C53890",
        "evaluation": "leave one participant out; mean absolute error in BPM",
        "average": average,
        "per_subject": per_subject,
        "per_activity": per_activity,
        "saved_model": {
            "trained_on": training,
            "held_out": HOLD_OUT,
            "held_out_error": hold_out_error,
        },
    }
    MODEL_PATH.with_name("metrics.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved model: error on {HOLD_OUT} (never trained on) = {hold_out_error:.2f} BPM")

    print("\nSanity check on synthetic signals (not an accuracy measure)")
    estimator = HeartRateEstimator()
    for name, settings in SCENARIOS.items():
        estimate = estimator.estimate(make_window(**settings))
        print(f"{name:16} generated={settings['bpm']:>3} BPM  estimated={estimate:6.1f} BPM")


if __name__ == "__main__":
    main()
