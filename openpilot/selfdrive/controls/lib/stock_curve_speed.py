"""openpilot 1.0 progressive roll-compensated slowdown for upcoming curves."""

from __future__ import annotations

import math
import numpy as np

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY

MAX_LAT_ACCEL = 1.95
LAT_ACCEL_BP = [1.95, 2.45, 3.00, 3.60]
ACCEL_OFFSET_VALS = [0.0, -0.45, -0.95, -1.30]
MAX_ACCEL_OFFSET = 1.30
ONSET_JERK_BP = [0.0, -0.45, -0.95, -1.30]
ONSET_JERK_VALS = [0.50, 0.65, 1.15, 1.45]
RELEASE_JERK = 0.65
LOOKAHEAD_TIME = 6.0
MIN_NODE_SPEED = 3.0


class CurveSpeed:
  def __init__(self, dt: float):
    self.dt = float(dt)
    self.accel_offset = 0.0

  def reset(self) -> None:
    self.accel_offset = 0.0

  def update(self, model, roll: float, *, v_ego: float | None = None, current_curvature: float = 0.0) -> float:
    target = 0.0
    safe_roll = float(roll) if math.isfinite(float(roll)) else 0.0
    v_ego_safe = float(v_ego) if (v_ego is not None and math.isfinite(float(v_ego))) else None
    if model is not None:
      t_list = list(model.position.t)
      v_list = list(model.velocity.x)
      yr_list = list(model.orientationRate.z)
      n = min(len(t_list), len(v_list), len(yr_list))
      if n > 0:
        t_arr = np.asarray(t_list[:n], dtype=float)
        v_arr = np.asarray(v_list[:n], dtype=float)
        yr_arr = np.asarray(yr_list[:n], dtype=float)
        valid = np.isfinite(t_arr) & np.isfinite(v_arr) & np.isfinite(yr_arr) & (v_arr >= MIN_NODE_SPEED)

        if math.isfinite(current_curvature) and abs(current_curvature) > 1e-6:
          k_now = float(current_curvature)
        else:
          near_mask = valid & (t_arr <= 0.4)
          if np.any(near_mask):
            k_now = float(np.median(yr_arr[near_mask] / v_arr[near_mask]))
          else:
            k_now = 0.0

        peak_lat = 0.0
        peak_future_k = 0.0
        for i in range(n):
          t_i = float(t_arr[i])
          if not valid[i] or t_i >= LOOKAHEAD_TIME:
            continue
          if n >= 3:
            s = min(max(i - 1, 0), n - 3)
            if valid[s] and valid[s + 1] and valid[s + 2]:
              yr_i = float(np.median(yr_arr[s:s + 3]))
            else:
              yr_i = float(yr_arr[i])
          else:
            yr_i = float(yr_arr[i])

          v_node = float(v_arr[i])
          k_i = yr_i / v_node
          if 0.4 <= t_i <= 3.0:
            peak_future_k = max(peak_future_k, abs(k_i))

          v_eff = max(v_ego_safe, v_node) if (v_ego_safe is not None and v_ego_safe > MIN_NODE_SPEED) else v_node
          tail_w = float(np.interp(t_i, [4.5, 6.0], [1.0, 0.65]))
          roll_w = 0.0 if (abs(k_now) > 0.0015 and (k_i * k_now) < 0.0) else float(np.interp(t_i, [1.0, 3.0], [1.0, 0.35]))
          raw_lat = (v_eff ** 2) * k_i
          if abs(raw_lat) < 0.35:
            continue
          eff_lat = abs(raw_lat - ACCELERATION_DUE_TO_GRAVITY * safe_roll * roll_w) * tail_w
          if eff_lat > peak_lat:
            peak_lat = eff_lat

        if peak_lat > MAX_LAT_ACCEL:
          target = float(np.interp(peak_lat, LAT_ACCEL_BP, ACCEL_OFFSET_VALS))
          if abs(k_now) > 0.0025 and peak_future_k < 0.75 * abs(k_now) and peak_lat < LAT_ACCEL_BP[1]:
            exit_scale = float(np.interp(peak_future_k / max(abs(k_now), 1e-4), [0.35, 0.75], [0.0, 1.0]))
            target *= exit_scale

    if target < self.accel_offset:
      onset_jerk = float(np.interp(target, ONSET_JERK_BP[::-1], ONSET_JERK_VALS[::-1]))
      max_down_step = onset_jerk * self.dt
      self.accel_offset = float(max(target, self.accel_offset - max_down_step))
    else:
      max_up_step = RELEASE_JERK * self.dt
      self.accel_offset = float(min(target, self.accel_offset + max_up_step))
    return self.accel_offset
