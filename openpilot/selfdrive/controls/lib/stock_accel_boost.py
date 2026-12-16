"""openpilot 1.0 open-road acceleration boost for Scarab Autospeed."""

from __future__ import annotations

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


class AccelBoost:
  def __init__(self, dt: float = DT_MDL):
    self.plan_ahead_filter = FirstOrderFilter(0.0, 0.3, dt, initialized=False)
    self.bias_filter = FirstOrderFilter(0.0, 1.0, dt)

  def reset(self) -> None:
    self.plan_ahead_filter.initialized = False
    self.bias_filter.x = 0.0

  def update(self, sm, output_a_target_e2e: float, curve_offset: float, *, camera_bump_capped: bool = False) -> float:
    bias, gain = get_accel_boost(sm['selfdriveState'].personality)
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

    gas_boost = gate * gain * max(float(output_a_target_e2e), 0.0)
    return float(output_a_target_e2e + gas_boost + self.bias_filter.x)
