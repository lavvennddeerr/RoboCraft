"""The pulse expected for one person from their movement, learned from PPG-DaLiA.

Train and evaluate (run from the project folder; the dataset is never copied into the project):
    python -m data_processing.personal_pulse "path/to/PPG_FieldStudy"

What is learned
- Inputs: accelerometer only, and only the past: how much the wrist moves now, how much it moved
  over the last 30 s, 2 min and 10 min, the share of the last 5 min spent moving, and the time
  since it last moved. Never the pulse itself, never age, weight or gender.
- Target: the dataset's reference pulse (chest ECG).
- General model: trained on the OTHER subjects only.
- Personal model: a small model trained on one subject's own data. Its inputs are the movement
  features and the general model's expectation, so it learns how this person differs.

How it is judged (rule fixed before any result was seen)
- Each subject's recording is cut into 4 time blocks. Each block is held out in turn; training
  never uses the held-out block or the 2 minutes on either side of it (neighbouring pulses are
  alike, so they would leak the answer). Every number below is on held-out blocks only.
- A subject's personal model is kept only if its held-out error (mean absolute error, BPM) is
  lower than the general model's on the same blocks. Otherwise that subject uses the general model.
- The feature as a whole counts as better only if the average error over all subjects is lower
  AND the personal model wins for at least 10 of the 15 subjects.

Nothing about the subjects is saved except their dataset number (S1..S15), the models, and the
error numbers. The questionnaire (age, weight, gender, ...) is never read.
"""

from __future__ import annotations

import json
import math
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "personal_pulse.joblib"
METRICS_PATH = MODEL_PATH.with_name("personal_metrics.json")

STEP_SECONDS = 2.0  # one watch window every 2 s
WINDOW_SECONDS = 8  # each window covers 8 s
ACC_HZ = 32
MOVING_G = 0.10  # the detector's "moving" line (exercise limits above it)
EWMA_SECONDS = (30.0, 120.0, 600.0)
SHARE_SECONDS = 300.0
# Two limits that keep the inputs inside what the recordings contain (chosen after the first
# version expected only 50 BPM at rest for S1 in the simulator; not from the held-out scores):
# - A still wrist moves 0.003-0.09 g in the recordings; the finer differences below 0.02 g
#   mostly tell the protocol's activities apart (driving, lunch), not the person. Below this
#   floor every value counts as the floor.
# - Most subjects were never still for more than 10-15 minutes, so "time since moving" stops
#   at 10 minutes (a new history also starts there: "rested").
MOVEMENT_FLOOR_G = 0.02
SINCE_CAP_SECONDS = 600.0
FEATURE_NAMES = [
    "movement_g",
    "movement_30s", "movement_2min", "movement_10min",
    "share_moving_5min",
    "minutes_since_moving",
]

BLOCKS = 4
PURGE_SECONDS = 120.0
MIN_WINS = 10  # of 15 subjects
CLOSE_FLOOR_BPM = 5.0
GAP_FLOOR_BPM = 20.0


class ActivityHistory:
    """Movement history for one wearer, one window (2 s) at a time. Training and the live
    simulator both use this class, so the inputs always mean the same thing."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._ewma = [None] * len(EWMA_SECONDS)
        self._recent: list[bool] = []
        self._since_moving = SINCE_CAP_SECONDS

    def update(self, movement_g: float) -> np.ndarray:
        """Add one window's movement (g) and return the inputs for the expected pulse."""
        raw = float(movement_g) if math.isfinite(movement_g) else 0.0
        m = max(raw, MOVEMENT_FLOOR_G)
        for index, tau in enumerate(EWMA_SECONDS):
            alpha = 1 - math.exp(-STEP_SECONDS / tau)
            previous = self._ewma[index]
            self._ewma[index] = m if previous is None else previous + alpha * (m - previous)
        self._recent.append(raw >= MOVING_G)
        keep = int(SHARE_SECONDS / STEP_SECONDS)
        if len(self._recent) > keep:
            del self._recent[: len(self._recent) - keep]
        self._since_moving = 0.0 if raw >= MOVING_G else min(SINCE_CAP_SECONDS, self._since_moving + STEP_SECONDS)
        return np.array(
            [m, *self._ewma, sum(self._recent) / len(self._recent), self._since_moving / 60.0]
        )


def history_features(movement: np.ndarray) -> np.ndarray:
    history = ActivityHistory()
    return np.array([history.update(value) for value in movement])


def general_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.05, max_iter=200, max_depth=4,
        min_samples_leaf=50, random_state=0,
    )


def personal_model() -> HistGradientBoostingRegressor:
    """Small on purpose: about 4,000 windows per subject."""
    return HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.05, max_iter=150, max_depth=3,
        min_samples_leaf=30, random_state=0,
    )


@dataclass
class Subject:
    movement: np.ndarray  # g, one per window
    bpm: np.ndarray  # reference pulse (ECG), one per window
    X: np.ndarray  # history features


def read_subject(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Movement per window and the reference pulse. Reads only the wrist accelerometer and the
    labels. Only open official dataset files: loading a pickle can run code."""
    from data_processing.replay import load_subject  # reads the official layout and checks it

    data = load_subject(path)
    acc, bpm = data["acc"], data["bpm"]
    movement = np.empty(len(bpm))
    samples = WINDOW_SECONDS * ACC_HZ
    for index in range(len(bpm)):
        start = int(index * STEP_SECONDS * ACC_HZ)
        window = acc[start : start + samples]
        # the same number as features.py "movement_level" (spread of the total acceleration)
        movement[index] = float(np.linalg.norm(window, axis=1).std()) if len(window) == samples else np.nan
    return movement, bpm


def find_files(root: Path) -> dict[str, Path]:
    found = {p.stem: p for p in root.glob("S*/S*.pkl") if re.fullmatch(r"S\d+", p.stem)}
    return dict(sorted(found.items(), key=lambda item: int(item[0][1:])))


def load_all(root: Path) -> dict[str, Subject]:
    """Movement and pulse per subject, cached next to the dataset (never in the project)."""
    files = find_files(root)
    cache = root / "personal_pulse_cache.npz"
    raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as saved:
                if set(saved["names"].tolist()) == set(files):
                    raw = {n: (saved[f"{n}_m"], saved[f"{n}_y"]) for n in files}
                    print(f"using saved movement and pulse: {cache.name}")
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            raw = {}
    if not raw:
        for name, path in files.items():
            print(f"reading {name} ...", flush=True)
            raw[name] = read_subject(path)
        arrays = {"names": np.array(list(files))}
        for name, (m, y) in raw.items():
            arrays[f"{name}_m"], arrays[f"{name}_y"] = m, y
        try:
            np.savez(cache, **arrays)
        except OSError:
            print("could not save the cache (continuing)")
    subjects = {}
    for name, (movement, bpm) in raw.items():
        valid = np.isfinite(movement) & np.isfinite(bpm)
        movement = np.where(np.isfinite(movement), movement, 0.0)
        X = history_features(movement)  # the history runs over every window, in order
        subjects[name] = Subject(movement[valid], bpm[valid], X[valid])
    return subjects


def block_masks(count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, test) masks for 4 contiguous time blocks, with a purge gap around each test block."""
    edges = np.linspace(0, count, BLOCKS + 1).astype(int)
    purge = int(PURGE_SECONDS / STEP_SECONDS)
    index = np.arange(count)
    masks = []
    for block in range(BLOCKS):
        start, end = edges[block], edges[block + 1]
        test = (index >= start) & (index < end)
        train = (index < start - purge) | (index >= end + purge)
        masks.append((train, test))
    return masks


def evaluate(subjects: dict[str, Subject]) -> dict:
    names = list(subjects)
    results = {}
    print(f"\n{'subject':8}{'windows':>8}{'general':>9}{'personal':>10}{'own only':>10}  kept")
    for name in names:
        others = [n for n in names if n != name]
        general = general_model().fit(
            np.concatenate([subjects[n].X for n in others]),
            np.concatenate([subjects[n].bpm for n in others]),
        )
        subject = subjects[name]
        expected_general = general.predict(subject.X)
        X_personal = np.column_stack([subject.X, expected_general])
        held_general, held_personal, held_own = [], [], []
        residual_personal, residual_general, still_mask = [], [], []
        for train, test in block_masks(len(subject.bpm)):
            personal = personal_model().fit(X_personal[train], subject.bpm[train])
            own = personal_model().fit(subject.X[train], subject.bpm[train])  # reported only
            predicted = personal.predict(X_personal[test])
            held_personal.append(np.abs(predicted - subject.bpm[test]))
            held_general.append(np.abs(expected_general[test] - subject.bpm[test]))
            held_own.append(np.abs(own.predict(subject.X[test]) - subject.bpm[test]))
            residual_personal.append(subject.bpm[test] - predicted)
            residual_general.append(subject.bpm[test] - expected_general[test])
            still_mask.append(subject.movement[test] < MOVING_G)
        mae = {
            "general": float(np.concatenate(held_general).mean()),
            "personal": float(np.concatenate(held_personal).mean()),
            "own_data_only": float(np.concatenate(held_own).mean()),
        }
        kept = mae["personal"] < mae["general"]
        residual = np.concatenate(residual_personal if kept else residual_general)
        still = np.concatenate(still_mask)
        results[name] = {
            "windows": int(len(subject.bpm)),
            "held_out_mae_bpm": mae,
            "personal_kept": bool(kept),
            "residual_at_rest": residual[still],
        }
        print(
            f"{name:8}{len(subject.bpm):>8}{mae['general']:>9.2f}{mae['personal']:>10.2f}"
            f"{mae['own_data_only']:>10.2f}  {'yes' if kept else 'no'}",
            flush=True,
        )
    return results


def thresholds(residual_at_rest: np.ndarray) -> dict[str, float]:
    """From held-out errors while not moving: 'close to expected' and 'large unexplained gap'."""
    if len(residual_at_rest) < 50:
        return {"close_bpm": CLOSE_FLOOR_BPM, "gap_bpm": GAP_FLOOR_BPM, "basis_windows": int(len(residual_at_rest))}
    close = max(CLOSE_FLOOR_BPM, float(np.percentile(np.abs(residual_at_rest), 50)))
    gap = max(GAP_FLOOR_BPM, float(np.percentile(residual_at_rest, 97.5)))
    return {"close_bpm": round(close, 1), "gap_bpm": round(gap, 1), "basis_windows": int(len(residual_at_rest))}


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit('Usage: python -m data_processing.personal_pulse "path/to/PPG_FieldStudy"')
    subjects = load_all(Path(sys.argv[1]))
    if len(subjects) < 3:
        sys.exit(f"Need the subject files; found {list(subjects)}")
    results = evaluate(subjects)
    names = list(results)
    general_avg = float(np.mean([r["held_out_mae_bpm"]["general"] for r in results.values()]))
    personal_avg = float(np.mean([r["held_out_mae_bpm"]["personal"] for r in results.values()]))
    own_avg = float(np.mean([r["held_out_mae_bpm"]["own_data_only"] for r in results.values()]))
    wins = sum(r["personal_kept"] for r in results.values())
    better = personal_avg < general_avg and wins >= MIN_WINS
    print(f"{'AVERAGE':16}{general_avg:>9.2f}{personal_avg:>10.2f}{own_avg:>10.2f}")
    print(f"\npersonal model better for {wins} of {len(names)} subjects; "
          f"rule: lower average AND at least {MIN_WINS} wins -> {'BETTER' if better else 'NOT BETTER'}")

    people = {}
    for name in names:
        subject = subjects[name]
        others = [n for n in names if n != name]
        general = general_model().fit(
            np.concatenate([subjects[n].X for n in others]),
            np.concatenate([subjects[n].bpm for n in others]),
        )
        entry = {"general": general, "kind": "general"}
        if results[name]["personal_kept"]:
            X_personal = np.column_stack([subject.X, general.predict(subject.X)])
            entry["personal"] = personal_model().fit(X_personal, subject.bpm)
            entry["kind"] = "personal"
        entry.update(thresholds(results[name]["residual_at_rest"]))
        people[name] = entry

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"feature_names": FEATURE_NAMES, "people": people}, MODEL_PATH, compress=3)
    report = {
        "dataset": "PPG-DaLiA (CC BY 4.0), doi:10.24432/C53890; 15 anonymised subjects",
        "what": "pulse expected from wrist movement and recent activity; error in BPM on held-out time blocks",
        "inputs": FEATURE_NAMES,
        "evaluation": f"{BLOCKS} contiguous time blocks per subject, {PURGE_SECONDS:.0f} s purge on each side",
        "rule": f"personal kept if its held-out error is lower than the general model's; "
                f"better overall if the average is lower and it wins for at least {MIN_WINS} subjects",
        "average_held_out_mae_bpm": {"general": general_avg, "personal": personal_avg, "own_data_only": own_avg},
        "personal_wins": wins,
        "overall_better": better,
        "per_subject": {
            name: {
                "windows": r["windows"],
                "held_out_mae_bpm": r["held_out_mae_bpm"],
                "uses": people[name]["kind"],
                "close_bpm": people[name]["close_bpm"],
                "gap_bpm": people[name]["gap_bpm"],
            }
            for name, r in results.items()
        },
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nsaved {MODEL_PATH.name} and {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
