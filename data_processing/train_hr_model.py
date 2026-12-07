"""Train and evaluate the heart-rate model on PPG-DaLiA.

Run from the project folder:
    python -m data_processing.train_hr_model "path/to/PPG_FieldStudy"

How the scores are produced
- S15 is kept for the very end. Choosing between the cleaning options below uses
  S1-S14 only, so S15 is a fair final test. It is used once.
- Every "unseen" score comes from a participant the model did not train on.
- Cleaning and balancing change the TRAINING windows only. Test windows are never changed.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from data_processing.features import FEATURE_NAMES, PPG_FEATURES, features
from data_processing.hr_estimator import MODEL_PATH, HeartRateEstimator
from data_processing.preprocessing import VARIANTS, label_noise_mask, prepare_training
from data_processing.replay import ACTIVITY_HZ, SHIFT_SECONDS, load_subject
from data_processing.synthetic import SCENARIOS, make_window
from shared.sensor_window import ACC_HZ, ACC_SAMPLES, PPG_HZ, PPG_SAMPLES

HOLD_OUT = "S15"  # fixed before seeing any result
# Rule fixed before seeing any result: switch away from "baseline" only if another
# option lowers the average error by at least this much (BPM). Smaller differences
# are within the noise of 14 participants.
MIN_GAIN = 0.10
ONLY_PPG = slice(0, len(PPG_FEATURES))
ALL_COLUMNS = slice(None)


def new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=300,
        early_stopping=False,
        random_state=0,
    )


def fit(X, y, weights=None, columns=ALL_COLUMNS) -> HistGradientBoostingRegressor:
    return new_model().fit(X[:, columns], y, sample_weight=weights)


def stats(errors: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(errors.mean()),
        "within_5": float((errors <= 5).mean() * 100),
        "within_10": float((errors <= 10).mean() * 100),
    }


def average_stats(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def subject_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Features, reference BPM, activity id for the valid windows, and how many were dropped.

    A window is dropped if any of its values is missing (NaN) or infinite.
    """
    subject = load_subject(path)
    rows, activities, valid = [], [], []
    for index in range(len(subject["bpm"])):
        second = index * SHIFT_SECONDS
        ppg = subject["ppg"][second * PPG_HZ :][:PPG_SAMPLES]
        acc = subject["acc"][second * ACC_HZ :][:ACC_SAMPLES]
        if len(ppg) != PPG_SAMPLES or len(acc) != ACC_SAMPLES:
            raise ValueError(f"{path.name}: recording is shorter than its labels")
        ok = bool(
            np.isfinite(ppg).all()
            and np.isfinite(acc).all()
            and np.isfinite(subject["bpm"][index])
        )
        row = features(ppg, acc) if ok else np.zeros(len(FEATURE_NAMES))
        ok = ok and bool(np.isfinite(row).all())
        labels = subject["activity"][second * ACTIVITY_HZ : (second + 8) * ACTIVITY_HZ]
        rows.append(row)
        activities.append(np.bincount(labels).argmax())
        valid.append(ok)
    valid = np.array(valid)
    return (
        np.array(rows)[valid],
        subject["bpm"][valid],
        np.array(activities)[valid],
        int((~valid).sum()),
    )


def find_files(root: Path) -> dict[str, Path]:
    found = {p.stem: p for p in root.glob("S*/S*.pkl") if re.fullmatch(r"S\d+", p.stem)}
    return dict(sorted(found.items(), key=lambda item: int(item[0][1:])))


def cache_key() -> str:
    """Changes whenever the code that makes the features changes."""
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("features.py", "replay.py", Path(__file__).name):
        digest.update((package / name).read_bytes())
    return digest.hexdigest()[:12]


def load_tables(files: dict[str, Path], cache_file: Path | None):
    """Feature tables for every participant. Saved next to the data to save time next run."""
    if cache_file is not None and cache_file.exists():
        try:
            with np.load(cache_file, allow_pickle=False) as saved:
                if set(saved["names"].tolist()) == set(files):
                    print(f"using saved features: {cache_file.name}")
                    tables = {n: (saved[f"{n}_X"], saved[f"{n}_y"], saved[f"{n}_a"]) for n in files}
                    return tables, {n: int(saved[f"{n}_dropped"]) for n in files}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            print("saved features could not be read, computing them again")

    tables, dropped = {}, {}
    for name, path in files.items():
        print(f"reading {name} ...", flush=True)
        X, y, activity, count = subject_table(path)
        tables[name], dropped[name] = (X, y, activity), count

    if cache_file is not None:
        arrays = {"names": np.array(list(files))}
        for name, (X, y, activity) in tables.items():
            arrays.update({f"{name}_X": X, f"{name}_y": y, f"{name}_a": activity})
            arrays[f"{name}_dropped"] = np.array(dropped[name])
        temporary = cache_file.with_name(cache_file.stem + "_tmp.npz")
        try:
            np.savez(temporary, **arrays)
            temporary.replace(cache_file)
        except OSError:
            print("could not save the features file (continuing without it)")
    return tables, dropped


def show_row(label: str, row: dict[str, float]) -> None:
    print(f"{label:46}{row['mae']:>8.2f}{row['within_5']:>9.1f}%{row['within_10']:>9.1f}%")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m data_processing.train_hr_model "path/to/PPG_FieldStudy"')
    root = Path(sys.argv[1])
    files = find_files(root)
    development = [name for name in files if name != HOLD_OUT]
    if HOLD_OUT not in files or len(development) < 3:
        sys.exit(f"Need {HOLD_OUT} and at least 3 other subject files; found {list(files)}")

    tables, dropped = load_tables(files, root / f"hr_features_{cache_key()}.npz")

    print("\n== 1. Data checks ==")
    total = sum(len(tables[name][1]) for name in files)
    bad = {name: count for name, count in dropped.items() if count}
    print(f"windows used: {total}")
    print(f"windows dropped for missing or infinite values: {sum(dropped.values())}", bad or "")
    removed = sum(int((~label_noise_mask(tables[name][1])).sum()) for name in development)
    kept = sum(len(tables[name][1]) for name in development)
    print(
        f"training windows whose reference BPM looks like an error: {removed} "
        f"of {kept} ({100 * removed / kept:.2f}%)"
    )

    print("\n== 2. Which preparation works best? (unseen participant, S1-S14 only) ==")
    names = list(VARIANTS)
    print(f"{'subject':9}" + "".join(f"{name:>15}" for name in names))
    errors = {name: {} for name in names}
    for subject in development:
        others = [n for n in development if n != subject]
        X_test, y_test, _ = tables[subject]
        for name in names:
            X, y, weights = prepare_training(tables, others, **VARIANTS[name])
            errors[name][subject] = np.abs(fit(X, y, weights).predict(X_test) - y_test)
        print(
            f"{subject:9}" + "".join(f"{errors[n][subject].mean():>15.2f}" for n in names),
            flush=True,
        )
    average = {n: float(np.mean([e.mean() for e in errors[n].values()])) for n in names}
    print(f"{'AVERAGE':9}" + "".join(f"{average[n]:>15.2f}" for n in names))
    better = {
        n: sum(
            errors[n][s].mean() < errors["baseline"][s].mean() - 1e-9 for s in development
        )
        for n in names
    }
    print(f"{'better':9}" + "".join(f"{str(better[n]) + '/' + str(len(development)):>15}" for n in names))
    print("(better = number of participants where it beat baseline)")

    best = min(average, key=average.get)
    chosen = best if average["baseline"] - average[best] >= MIN_GAIN else "baseline"
    print(
        f"\nBest average: {best} ({average[best]:.2f}). Baseline: {average['baseline']:.2f}. "
        f"Required gain: {MIN_GAIN:.2f}. Chosen: {chosen}"
    )

    print(f"\n== 3. Chosen preparation ({chosen}): with and without movement, unseen participants ==")
    print(f"{'subject':9}{'windows':>8}{'peak only':>11}{'PPG only':>10}{'PPG+motion':>12}")
    per_subject, errors_ppg = {}, {}
    for subject in development:
        others = [n for n in development if n != subject]
        X_test, y_test, _ = tables[subject]
        X, y, weights = prepare_training(tables, others, **VARIANTS[chosen])
        errors_ppg[subject] = np.abs(
            fit(X, y, weights, ONLY_PPG).predict(X_test[:, ONLY_PPG]) - y_test
        )
        per_subject[subject] = {
            "windows": len(y_test),
            "peak_only": float(np.abs(X_test[:, 0] - y_test).mean()),
            "ppg_only": float(errors_ppg[subject].mean()),
            "ppg_motion": float(errors[chosen][subject].mean()),
        }
        row = per_subject[subject]
        print(
            f"{subject:9}{row['windows']:>8}{row['peak_only']:>11.2f}"
            f"{row['ppg_only']:>10.2f}{row['ppg_motion']:>12.2f}",
            flush=True,
        )
    mean_of = {
        key: float(np.mean([row[key] for row in per_subject.values()]))
        for key in ("peak_only", "ppg_only", "ppg_motion")
    }
    print(
        f"{'AVERAGE':17}{mean_of['peak_only']:>11.2f}"
        f"{mean_of['ppg_only']:>10.2f}{mean_of['ppg_motion']:>12.2f}"
    )

    activity_all = np.concatenate([tables[s][2] for s in development])
    motion_all = np.concatenate([errors[chosen][s] for s in development])
    ppg_all = np.concatenate([errors_ppg[s] for s in development])
    per_activity = {}
    print("\nBy activity id (see the dataset readme for names)")
    print(f"{'id':>3}{'windows':>9}{'PPG only':>10}{'PPG+motion':>12}")
    for number in np.unique(activity_all):
        mask = activity_all == number
        row = {
            "windows": int(mask.sum()),
            "ppg_only": float(ppg_all[mask].mean()),
            "ppg_motion": float(motion_all[mask].mean()),
        }
        per_activity[int(number)] = row
        print(f"{number:>3}{row['windows']:>9}{row['ppg_only']:>10.2f}{row['ppg_motion']:>12.2f}")

    # Final model: trained on S1-S14, then tested once on S15.
    X, y, weights = prepare_training(tables, development, **VARIANTS[chosen])
    final = fit(X, y, weights)
    X_seen = np.concatenate([tables[s][0] for s in development])
    y_seen = np.concatenate([tables[s][1] for s in development])
    seen = stats(np.abs(final.predict(X_seen) - y_seen))
    X_hold, y_hold, _ = tables[HOLD_OUT]
    hold = stats(np.abs(final.predict(X_hold) - y_hold))
    hold_ppg = stats(np.abs(fit(X, y, weights, ONLY_PPG).predict(X_hold[:, ONLY_PPG]) - y_hold))
    hold_peak = stats(np.abs(X_hold[:, 0] - y_hold))
    unseen = average_stats([stats(errors[chosen][s]) for s in development])

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": final,
            "feature_names": FEATURE_NAMES,
            "trained_on": development,
            "preparation": chosen,
        },
        MODEL_PATH,
        compress=3,
    )
    report = {
        "dataset": "PPG-DaLiA (CC BY 4.0), doi:10.24432/C53890",
        "evaluation": "mean absolute error in BPM; choice of preparation uses S1-S14 only",
        "preparations_average_error": average,
        "chosen_preparation": chosen,
        "min_gain_rule": MIN_GAIN,
        "windows_dropped_for_missing_values": dropped,
        "per_subject": per_subject,
        "per_activity": per_activity,
        "final_model": {
            "trained_on": development,
            "training_windows_seen": seen,
            "unseen_S1_to_S14_average": unseen,
            "held_out": HOLD_OUT,
            "held_out_ppg_motion": hold,
            "held_out_ppg_only": hold_ppg,
            "held_out_peak_only": hold_peak,
        },
    }
    MODEL_PATH.with_name("metrics.json").write_text(json.dumps(report, indent=2))

    print("\n== 4. ACCURACY SUMMARY (error in BPM: lower is better) ==")
    print(f"{'':46}{'average':>8}{'within 5':>10}{'within 10':>10}")
    show_row("Training windows S1-S14 (model has SEEN them)", seen)
    show_row("Unseen participants S1-S14 (average)", unseen)
    show_row(f"{HOLD_OUT}, never used for any choice (PPG+motion)", hold)
    show_row(f"{HOLD_OUT} (PPG only)", hold_ppg)
    show_row(f"{HOLD_OUT} (no model, strongest peak only)", hold_peak)
    print("Training error is lower because the model learned from those windows.")
    print("Report the unseen numbers as the accuracy of the system, not the training row.")

    print("\nSanity check on synthetic signals (not an accuracy measure)")
    estimator = HeartRateEstimator()
    for name, settings in SCENARIOS.items():
        estimate = estimator.estimate(make_window(**settings))
        print(f"{name:16} generated={settings['bpm']:>3} BPM  estimated={estimate:6.1f} BPM")


if __name__ == "__main__":
    main()
