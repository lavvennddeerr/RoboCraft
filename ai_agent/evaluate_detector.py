"""Measure how often the danger detector raises a FALSE alarm on real recordings.

Run from the project folder (train the heart-rate model first):
    python -m ai_agent.evaluate_detector "path/to/PPG_FieldStudy"

What this can and cannot show
- PPG-DaLiA people did ordinary activities. Nobody had an emergency. So every alert in sections
  1-4 and 6 is a false alarm, and a lower number is better.
- It CANNOT show that the detector catches a real emergency, because there is no real emergency
  data. Section 5 is a SIMULATION: the real movement and signal clarity from the recordings, with
  the pulse replaced by a fast one. It shows how much delay the checks add, nothing more.

How the numbers are produced
- Heart-rate estimates for S1-S14 come from a model that never saw that participant.
- Every choice is made from S1-S14 only. S15 is printed last, for reporting. Do not change a
  setting after looking at it.
- The detector gets the same inputs as live use: pulse estimate, movement, signal clarity.
  The dataset's ECG reference and activity labels are used only to explain the results.
- The clarity limit is chosen by a rule written BEFORE the resting-window numbers were seen:
  the strictest limit that still rejects at most MAX_REJECTED_AT_REST of the resting windows.
"""

from __future__ import annotations
from ai_agent.models import PatientProfile
import sys
import zipfile
from dataclasses import replace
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
CLARITY_STEPS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
PERSIST_STEPS = [0, 10, 30, 60, 120, 300]
# Fixed before seeing the numbers: losing more than 1 resting window in 5 would mean asking the
# wearer to re-measure too often, and would slow down alerts.
MAX_REJECTED_AT_REST = 0.20
INJECTED_BPM = 150.0  # pulse used in the simulated emergency
INJECTED_MINUTES = 5
STILL_SECONDS = 30  # an episode starts only where the wrist was already still this long
DEFAULT = DetectorConfig()
FIRST_GUESS_LIMIT = 0.30  # the placeholder used before real data was checked


def activity_name(number: int) -> str:
    return f"{number} {ACTIVITY_NAMES.get(number, '?')}"


def choose_limit(rejected_share: dict[float, float]) -> float:
    """Strictest clarity limit whose share of rejected resting windows is within the budget."""
    allowed = [limit for limit, share in rejected_share.items() if share <= MAX_REJECTED_AT_REST]
    return max(allowed) if allowed else 0.0


def with_limit(config: DetectorConfig, clarity: float) -> DetectorConfig:
    return replace(config, limits=replace(config.limits, min_concentration=clarity))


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


def replay(
    X: np.ndarray,
    estimates: np.ndarray,
    config: DetectorConfig,
    profile: PatientProfile | None = None,
) -> list[int]:
    """Window numbers where the detector alerts. Each alert is dismissed at once, like a user
    saying "I'm fine", so the detector goes quiet for its cool-down and can alert again later."""
    detector = EmergencyDetector(config, profile=profile)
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


def injected_delays(
    tables,
    estimates,
    config: DetectorConfig,
    subjects,
    profile: PatientProfile | None = None,
) -> list[float | None]:
    """SIMULATED emergencies. Start one every 30 s wherever the wrist has been still for
    STILL_SECONDS. For INJECTED_MINUTES the real movement and clarity are kept, but the pulse is
    replaced by INJECTED_BPM. Returns seconds until the alert, or None if there was none."""
    horizon = INJECTED_MINUTES * 60 // SHIFT_SECONDS
    still = STILL_SECONDS // SHIFT_SECONDS
    delays: list[float | None] = []
    for subject in subjects:
        X = tables[subject][0]
        at_rest = X[:, MOVEMENT_INDEX] < config.limits.rest_movement_g
        for start in range(0, len(X) - horizon, still):
            if not at_rest[start : start + still].all():
                continue
            fast = np.full(horizon, INJECTED_BPM)
            alerts = replay(X[start : start + horizon], fast, config, profile=profile)
            delays.append(alerts[0] * SHIFT_SECONDS if alerts else None)
    return delays


def variant_table(title, configs, tables, estimates, subjects) -> None:
    hours = sum(len(tables[s][1]) for s in subjects) * SHIFT_SECONDS / 3600
    print(f"\n{title}  ({len(subjects)} people, {hours:.1f} hours)")
    print(f"{'':44}{'alerts':>8}{'per hour':>10}{'people with 1+':>16}")
    for label, config in configs:
        per_subject = {s: replay(tables[s][0], estimates[s], config) for s in subjects}
        total = sum(len(a) for a in per_subject.values())
        affected = sum(1 for a in per_subject.values() if a)
        print(
            f"{label:44}{total:>8}{total / hours:>10.2f}"
            f"{str(affected) + '/' + str(len(subjects)):>16}"
        )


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
    start_limit = FIRST_GUESS_LIMIT
    at_rest = movement < DEFAULT.limits.rest_movement_g

    print("\n== 1. Is the signal-clarity check sensible? (S1-S14, unseen people) ==")
    print(f"All windows, no check: average error {error.mean():.2f} BPM, "
          f"{100 * (error > 10).mean():.1f}% of windows off by more than 10 BPM.")
    print(f"Resting windows only ({100 * at_rest.mean():.0f}% of all; the detector only acts on "
          f"these), no check: average error {error[at_rest].mean():.2f} BPM, "
          f"{100 * (error[at_rest] > 10).mean():.1f}% off by more than 10 BPM.")
    print(f"\n{'clarity limit':>14}{'rejected':>10}{'error if kept':>15}{'>10 off, kept':>15}"
          f"{'error if rejected':>19}   (resting windows)")
    rejected_share = {}
    for limit in CLARITY_STEPS:
        rejected = at_rest & (clarity < limit)
        kept = at_rest & ~rejected
        rejected_share[limit] = float(rejected.sum() / at_rest.sum())
        rejected_text = f"{error[rejected].mean():>19.2f}" if rejected.any() else f"{'-':>19}"
        print(
            f"{limit:>14.2f}{100 * rejected_share[limit]:>9.1f}%{error[kept].mean():>15.2f}"
            f"{100 * (error[kept] > 10).mean():>14.1f}%{rejected_text}"
        )
    chosen = choose_limit(rejected_share)
    print(f"\nRule (written before the numbers): the strictest limit that rejects at most "
          f"{100 * MAX_REJECTED_AT_REST:.0f}% of resting windows.")
    print(f"Chosen clarity limit: {chosen:.2f}   (first guess was {start_limit:.2f})")
    final = with_limit(DEFAULT, chosen)
    default_limit = DEFAULT.limits.min_concentration
    if abs(default_limit - chosen) > 1e-9:
        print(f"NOTE: signal_quality.py uses {default_limit:.2f} but the rule gives {chosen:.2f}. "
              "Tell Claude, so the default is updated.")
    else:
        print(f"This matches the default in signal_quality.py ({default_limit:.2f}).")

    print("\n== 2. What does 'at rest' look like in real data? (S1-S14) ==")
    print(f"{'activity':16}{'windows':>9}{'median movement':>17}{'at rest':>9}"
          f"{'clear >=' + format(start_limit, '.2f'):>14}{'clear >=' + format(chosen, '.2f'):>14}"
          f"{'real pulse >120':>17}")
    for number in np.unique(a_dev):
        mask = a_dev == number
        print(
            f"{activity_name(int(number)):16}{int(mask.sum()):>9}"
            f"{np.median(movement[mask]):>14.3f} g"
            f"{100 * at_rest[mask].mean():>8.0f}%"
            f"{100 * (clarity[mask] >= start_limit).mean():>13.0f}%"
            f"{100 * (clarity[mask] >= chosen).mean():>13.0f}%"
            f"{100 * (y_dev[mask] > DEFAULT.high_hr_bpm).mean():>16.1f}%"
        )
    print(f"(at rest = movement below {DEFAULT.limits.rest_movement_g:.2f} g; "
          f"'real pulse' = ECG reference, used here only to explain)")

    no_checks = DetectorConfig(persist_seconds=0, require_rest=False, require_quality=False)
    rest_only = DetectorConfig(persist_seconds=0, require_quality=False)
    layers = [
        ("A  one estimate, no checks", no_checks),
        ("B  + only when the wrist is at rest", rest_only),
        ("C  + signal-clarity check", replace(final, persist_seconds=0)),
        (f"D  + must last {final.persist_seconds:.0f} s (the detector)", final),
    ]
    print(f"\n== 3. False alarms (every alert here is false: nobody had an emergency) ==")
    print(f"Detector settings used below: clarity limit {chosen:.2f}")
    variant_table("Adding one protection at a time, S1-S14", layers, tables, estimates, development)

    variant_table(
        "Full detector, changing how long the pulse must stay abnormal, S1-S14",
        [(f"persist {s:>3} s", replace(final, persist_seconds=s)) for s in PERSIST_STEPS],
        tables, estimates, development,
    )
    print("A longer wait means fewer false alarms but a later alert for a real emergency.")

    hours = len(y_dev) * SHIFT_SECONDS / 3600
    print(f"\nFull detector (30 s), changing the clarity limit, S1-S14 ({hours:.1f} hours)")
    print(f"{'clarity limit':>14}{'alerts':>8}{'per hour':>10}{'people with 1+':>16}"
          f"{'ECG agrees':>12}")
    for limit in CLARITY_STEPS:
        config = with_limit(DEFAULT, limit)
        found = {s: replay(tables[s][0], estimates[s], config) for s in development}
        total = sum(len(a) for a in found.values())
        agreed = sum(
            1 for s, indices in found.items() for i in indices
            if tables[s][1][i] > config.high_hr_bpm or tables[s][1][i] < config.low_hr_bpm
        )
        print(
            f"{limit:>14.2f}{total:>8}{total / hours:>10.2f}"
            f"{str(sum(1 for a in found.values() if a)) + '/' + str(len(development)):>16}"
            f"{agreed:>12}"
        )
    print("'ECG agrees' = the pulse really was outside the range (a healthy person, e.g. cycling).\n"
          "Alerts without it were caused by a wrong pulse estimate.")

    alerts = {s: replay(tables[s][0], estimates[s], final) for s in development}
    print("\n== 4. Where do the detector's remaining alerts come from? (S1-S14) ==")
    rows: dict[int, list[int]] = {}
    for subject, indices in alerts.items():
        for index in indices:
            activity = int(tables[subject][2][index])
            reference = tables[subject][1][index]
            agrees = reference > final.high_hr_bpm or reference < final.low_hr_bpm
            rows.setdefault(activity, [0, 0])
            rows[activity][0] += 1
            rows[activity][1] += int(agrees)
    if rows:
        print(f"{'activity':16}{'alerts':>8}{'ECG also outside range':>26}")
        for activity, (count, agreed) in sorted(rows.items(), key=lambda item: -item[1][0]):
            print(f"{activity_name(activity):16}{count:>8}{agreed:>26}")
    else:
        print("no alerts")

    print("\n== 5. SIMULATED emergency: how much delay do the checks add? (S1-S14) ==")
    print(f"Real movement and clarity from the recordings, pulse replaced by {INJECTED_BPM:.0f} BPM "
          f"for {INJECTED_MINUTES} min,\nstarting wherever the wrist was already still for "
          f"{STILL_SECONDS} s. The pulse estimator is NOT tested here.")
    print(f"{'clarity limit':>14}{'episodes':>10}{'alert <=60 s':>14}{'<=120 s':>9}"
          f"{'<=300 s':>9}{'median delay':>14}")
    for limit in sorted({start_limit, chosen}):
        delays = injected_delays(tables, estimates, with_limit(DEFAULT, limit), development)
        found = np.array([d for d in delays if d is not None])

        def share(seconds: float) -> str:
            return f"{100 * (found <= seconds).sum() / len(delays):.0f}%" if delays else "-"

        median = f"{np.median(found):.0f} s" if len(found) else "-"
        print(f"{limit:>14.2f}{len(delays):>10}{share(60):>14}{share(120):>9}{share(300):>9}{median:>14}")

    print(f"\n== 6. {HOLD_OUT}, never used for any choice (report these, do not tune on them) ==")
    estimates[HOLD_OUT] = estimator.model.predict(tables[HOLD_OUT][0])
    variant_table(
        f"Adding one protection at a time, {HOLD_OUT}",
        layers + [(f"D' same, but clarity limit {start_limit:.2f}", with_limit(DEFAULT, start_limit))],
        tables, estimates, [HOLD_OUT],
    )

    print("\nNot measured: whether a real emergency is caught. Only the simulation in section 5\n"
          "and generated signals (python -m ai_agent.detector) test that.")


if __name__ == "__main__":
    main()
