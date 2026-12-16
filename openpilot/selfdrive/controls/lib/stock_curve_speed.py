"""openpilot 1.0 gentle slowdown for upcoming curves."""

from __future__ import annotations

import math
import numpy as np

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY

MAX_LAT_ACCEL = 2.8
MAX_ACCEL_OFFSET = 0.5
MAX_OFFSET_JERK = 0.5
LOOKAHEAD_TIME = 6.0


class CurveSpeed:
  def __init__(self, dt: float):
    self.dt = float(dt)
    self.accel_offset = 0.0

  def reset(self) -> None:
    self.accel_offset = 0.0

  def update(self, model, roll: float) -> float:
    target = 0.0
    safe_roll = float(roll) if math.isfinite(float(roll)) else 0.0
    if model is not None:
      for t, v, yaw_rate in zip(model.position.t, model.velocity.x, model.orientationRate.z, strict=False):
        lat_accel = float(v) * float(yaw_rate) - ACCELERATION_DUE_TO_GRAVITY * safe_roll
        if float(t) < LOOKAHEAD_TIME and abs(lat_accel) >= MAX_LAT_ACCEL:
          target = -MAX_ACCEL_OFFSET
          break
    max_step = MAX_OFFSET_JERK * self.dt
    self.accel_offset = float(np.clip(target, self.accel_offset - max_step, self.accel_offset + max_step))
    return self.accel_offset
