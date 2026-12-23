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
             should_stop_e2e: bool = False, desired_follow_dist: float | None = None,
             pitch: float = 0.0) -> float:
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
    lead_active = (lead_one is not None) and bool(getattr(lead_one, "status", False))
    d_rel_lead = float(getattr(lead_one, "dRel", 999.0)) if lead_active else 999.0
    clear_lead = (not lead_active) or (d_rel_lead > 55.0)
    if (v_cruise is not None and math.isfinite(v_cruise) and (v_cruise - v_ego) > 1.2
        and curve_offset == 0.0 and not camera_bump_capped and not should_stop_e2e
        and output_a_target_e2e > -0.15):
      gap_scale = float(np.interp(v_cruise - v_ego, [1.2, 5.0], [0.0, 1.0]))
      e2e_scale = float(np.interp(output_a_target_e2e, [-0.15, 0.05], [0.0, 1.0]))
      if v_ego > 3.0 and self.plan_ahead_filter.x >= -0.8 and clear_lead:
        cruise_target_bias = get_open_road_cruise_bias(personality) * gap_scale * e2e_scale
      if lead_active and desired_follow_dist is not None and v_ego >= 14.0:
        v_lead = float(getattr(lead_one, "vLead", v_ego))
        v_rel = float(getattr(lead_one, "vRel", v_lead - v_ego))
        a_lead = float(getattr(lead_one, "aLeadK", 0.0))
        if d_rel_lead > float(desired_follow_dist) + 4.0 and v_rel >= -0.8 and a_lead >= -0.35:
          excess_gap = d_rel_lead - (float(desired_follow_dist) + 4.0)
          follow_gap_scale = float(np.interp(excess_gap, [0.0, 12.0], [0.0, 1.0]))
          gap_close_bias = get_open_road_cruise_bias(personality) * 0.85 * follow_gap_scale * gap_scale * e2e_scale
          cruise_target_bias = max(cruise_target_bias, gap_close_bias)
      elif lead_active and v_ego < 14.0 and d_rel_lead > 5.0 and math.isfinite(pitch) and pitch >= -0.02:
        v_lead = float(getattr(lead_one, "vLead", v_ego))
        v_rel = float(getattr(lead_one, "vRel", v_lead - v_ego))
        a_lead = float(getattr(lead_one, "aLeadK", 0.0))
        if a_lead >= -0.15:
          pull_scale = float(np.interp(v_rel, [0.35, 2.2], [0.0, 1.0])) if v_rel > 0.35 else 0.0
          excess_scale = 0.0
          if v_ego > 2.5 and desired_follow_dist is not None and v_rel >= -0.2:
            excess_scale = float(np.interp(d_rel_lead - (float(desired_follow_dist) + 1.5), [0.0, 6.0], [0.0, 1.0]))
          low_scale = max(pull_scale, excess_scale)
          if low_scale > 0.0:
            low_bias = get_open_road_cruise_bias(personality) * 0.50 * low_scale * gap_scale * e2e_scale
            cruise_target_bias = max(cruise_target_bias, low_bias)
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
