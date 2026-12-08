"""Decide whether one window can be trusted, and whether the wrist is at rest.

Both numbers come from data_processing.features, so training, evaluation and live use agree:
- movement_level (g): how much the acceleration varies. Near 0 means the wrist is still.
- ppg_concentration: share of the pulse-signal power close to its strongest frequency.
  A clean pulse puts much of the power in one narrow peak. Noise spreads it out.

Where the limits come from
- min_concentration 0.20: chosen on real recordings (PPG-DaLiA S1-S14, unseen people) by a rule
  written before the numbers: the strictest limit that rejects at most 20% of the resting
  windows. At 0.20 it rejects 19.9% of them, and the average pulse error of the windows kept falls
  from 5.1 to 3.9 BPM. The first guess, 0.30, was set on generated signals and rejected 44% of
  resting windows, which delayed alerts in the simulation. Run ai_agent.evaluate_detector to
  see the table again. Generated pure noise passes this limit about 5% of the time, which the
  detector allows for (see signal_lost in detector.py).
- rest_movement_g 0.10: a starting value, but real data agrees: sitting 98% and working 92% of
  windows are below it, walking 2%, stairs 0%, cycling 6%.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from data_processing.features import FEATURE_NAMES

MOVEMENT_INDEX = FEATURE_NAMES.index("movement_level")
CONCENTRATION_INDEX = FEATURE_NAMES.index("ppg_concentration")


@dataclass(frozen=True)
class QualityLimits:
    min_concentration: float = 0.20
    rest_movement_g: float = 0.10

    def __post_init__(self) -> None:
        if not (0 <= self.min_concentration <= 1):
            raise ValueError("min_concentration must be between 0 and 1")
        if self.rest_movement_g <= 0:
            raise ValueError("rest_movement_g must be positive")


@dataclass(frozen=True)
class Quality:
    reliable: bool  # False: do not use this window's heart rate for any decision
    at_rest: bool  # True: the wrist is nearly still
    reason: str  # "ok", "no_clear_pulse" or "invalid_values"


def inputs_from_features(values) -> tuple[float, float]:
    """(movement in g, concentration) from one feature row made by features.py."""
    return float(values[MOVEMENT_INDEX]), float(values[CONCENTRATION_INDEX])


def assess(
    movement_g: float, concentration: float, limits: QualityLimits = QualityLimits()
) -> Quality:
    if not (math.isfinite(movement_g) and math.isfinite(concentration)):
        return Quality(reliable=False, at_rest=False, reason="invalid_values")
    at_rest = movement_g < limits.rest_movement_g
    if concentration < limits.min_concentration:
        return Quality(reliable=False, at_rest=at_rest, reason="no_clear_pulse")
    return Quality(reliable=True, at_rest=at_rest, reason="ok")
