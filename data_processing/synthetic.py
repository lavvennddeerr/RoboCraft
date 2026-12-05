"""Generated test windows. NOT human recordings, and not for measuring accuracy.

Run from the project folder:  python -m data_processing.synthetic
"""

from __future__ import annotations

import math
import random
import statistics
from datetime import datetime, timezone

from shared.sensor_window import ACC_HZ, ACC_SAMPLES, PPG_HZ, PPG_SAMPLES, SensorWindow

SCENARIOS = {
    "rest": {"bpm": 72, "motion_g": 0.01},
    "exercise": {"bpm": 150, "motion_g": 0.60},
    "high_hr_at_rest": {"bpm": 150, "motion_g": 0.01},
    "no_signal": {"bpm": 0, "motion_g": 0.01},
}
STEP_HZ = 2.5  # arm swing frequency used to imitate movement


def make_window(
    bpm: float,
    motion_g: float,
    seed: int = 0,
    noise: float = 0.05,
    timestamp: str | None = None,
) -> SensorWindow:
    """Build a window with a chosen pulse rate and movement strength."""
    rng = random.Random(seed)
    beat_hz = bpm / 60

    ppg = [
        (math.sin(2 * math.pi * beat_hz * i / PPG_HZ) if bpm > 0 else 0.0)
        + rng.gauss(0, noise)
        for i in range(PPG_SAMPLES)
    ]
    swing = [math.sin(2 * math.pi * STEP_HZ * i / ACC_HZ) for i in range(ACC_SAMPLES)]

    return SensorWindow(
        source="synthetic",
        timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        ppg=ppg,
        acc_x=[motion_g * s + rng.gauss(0, 0.005) for s in swing],
        acc_y=[0.5 * motion_g * s + rng.gauss(0, 0.005) for s in swing],
        acc_z=[1.0 + motion_g * s + rng.gauss(0, 0.005) for s in swing],  # 1 g = gravity
    )


def movement_level(window: SensorWindow) -> float:
    """How much the total acceleration varies (g). Near 0 means the wrist is still."""
    magnitude = [
        math.sqrt(x * x + y * y + z * z)
        for x, y, z in zip(window.acc_x, window.acc_y, window.acc_z)
    ]
    return statistics.pstdev(magnitude)


def main() -> None:
    for name, settings in SCENARIOS.items():
        window = make_window(**settings)
        print(
            f"{name:16} source={window.source} PPG={len(window.ppg)} "
            f"ACC={len(window.acc_x)} movement={movement_level(window):.3f} g"
        )


if __name__ == "__main__":
    main()
