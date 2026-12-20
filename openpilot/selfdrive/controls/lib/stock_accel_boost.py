"""openpilot 1.0 open-road acceleration boost for Scarab Autospeed."""

from __future__ import annotations

import math
import numpy as np
from openpilot.cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

PLAN_GATE = [-0.5, 1.0]  # m/s the plan runs ahead of holding current speed


def _personality_key(personality) -> int:
  return int(getattr(personality, "raw", personality))


def get_accel_boost(personality=log.LongitudinalPersonality.standard) -> tuple[float, float]:
  """Return (bias m/s^2, gain) for open-road driving; maps Carrot's moreRelaxed safely to relaxed."""
  key = _personality_key(personality)
  if key in (int(log.LongitudinalPersonality.moreRelaxed), int(log.LongitudinalPersonality.relaxed)):
    return 0.0, 0.0
  if key == int(log.LongitudinalPersonality.standard):
    return 0.15, 0.1
  if key == int(log.LongitudinalPersonality.aggressive):
    return 0.3, 0.2
  return 0.0, 0.0


def get_open_road_cruise_bias(personality=log.LongitudinalPersonality.standard) -> float:
  """Return gentle open-road accel bias (m/s^2) when well below v_cruise with a clear road."""
  key = _personality_key(personality)
  if key == int(log.LongitudinalPersonality.moreRelaxed):
    return 0.18
  if key == int(log.LongitudinalPersonality.relaxed):
    return 0.22
  if key == int(log.LongitudinalPersonality.standard):
    return 0.32
  if key == int(log.LongitudinalPersonality.aggressive):
    return 0.45
  return 0.18


class AccelBoost:
  def __init__(self, dt: float = DT_MDL):
    self.dt = float(dt)
    self.plan_ahead_filter = FirstOrderFilter(0.0, 0.3, dt, initialized=False)
    self.bias_filter = FirstOrderFilter(0.0, 1.0, dt)
    self.cruise_bias_filter = FirstOrderFilter(0.0, 0.8, dt)
    self._curve_exit_timer = 0.0

  def reset(self) -> None:
    self.plan_ahead_filter.initialized = False
    self.bias_filter.x = 0.0
    self.cruise_bias_filter.x = 0.0
    self._curve_exit_timer = 0.0

  def update(self, sm, output_a_target_e2e: float, curve_offset: float, *,
             camera_bump_capped: bool = False, v_cruise: float | None = None,
             should_stop_e2e: bool = False) -> float:
    personality = sm['selfdriveState'].personality
    bias, gain = get_accel_boost(personality)
    pos = sm['modelV2'].position
    v_ego = float(sm['carState'].vEgo)
    if len(pos.x) > 0 and len(pos.t) > 0 and float(pos.t[-1]) > 0.0:
      plan_ahead = float(pos.x[-1]) / float(pos.t[-1]) - max(v_ego, 1.0)
    else:
      plan_ahead = PLAN_GATE[0]
    self.plan_ahead_filter.update(plan_ahead)
    gate = (
      float(np.interp(self.plan_ahead_filter.x, PLAN_GATE, [0.0, 1.0]))
      if (curve_offset == 0.0 and not camera_bump_capped)
      else 0.0
    )
    self.bias_filter.x = min(self.bias_filter.x, bias * gate)
    self.bias_filter.update(bias * gate)

    cruise_target_bias = 0.0
    radar_state = sm["radarState"] if "radarState" in sm else None
    lead_one = getattr(radar_state, "leadOne", None) if radar_state is not None else None
    clear_lead = (lead_one is None) or (not bool(getattr(lead_one, "status", False))) or (float(getattr(lead_one, "dRel", 999.0)) > 55.0)
    if (v_cruise is not None and math.isfinite(v_cruise) and (v_cruise - v_ego) > 1.2
        and curve_offset == 0.0 and not camera_bump_capped and not should_stop_e2e
        and v_ego > 3.0 and output_a_target_e2e > -0.15
        and self.plan_ahead_filter.x >= -0.8 and clear_lead):
      gap_scale = float(np.interp(v_cruise - v_ego, [1.2, 5.0], [0.0, 1.0]))
      e2e_scale = float(np.interp(output_a_target_e2e, [-0.15, 0.05], [0.0, 1.0]))
      cruise_target_bias = get_open_road_cruise_bias(personality) * gap_scale * e2e_scale
    self.cruise_bias_filter.x = min(self.cruise_bias_filter.x, cruise_target_bias)
    self.cruise_bias_filter.update(cruise_target_bias)

    if curve_offset < -0.03:
      self._curve_exit_timer = 1.8
    else:
      self._curve_exit_timer = max(0.0, self._curve_exit_timer - self.dt)
    exit_scale = float(np.interp(self._curve_exit_timer, [0.0, 1.8], [1.0, 0.0]))
    total_bias = max(self.bias_filter.x, self.cruise_bias_filter.x) * exit_scale
    gas_boost = gate * gain * max(float(output_a_target_e2e), 0.0) * exit_scale
    return float(output_a_target_e2e + gas_boost + total_bias)
