"""Lightweight comfort and safety shaper for openpilot 1.0 longitudinal control.

Preserves Scarab E2E + Smart Lead Planner judgment while smoothing:
- low-speed traffic creep gap-opening surges,
- post-curve straight-line acceleration surges,
- final-stop comfort flare ("limousine stop"),
- early lead-deceleration anticipation, and
- sudden lead-acquisition / lane-change braking shocks.

Emergency braking and FCW/stop conditions always bypass shaping immediately.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL


def _safe_float(val, default: float = 0.0) -> float:
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


@dataclass(frozen=True)
class StockShapeResult:
  a_target: float
  a_raw: float
  shaped: bool = False
  stop_flared: bool = False
  lead_anticipated: bool = False


class StockComfortShaper:
  """Stateful asymmetric S-curve comfort shaper for OP 1.0 planner outputs."""

  def __init__(self, dt: float = DT_MDL):
    self.dt = max(1e-3, float(dt))
    self.prev_a = 0.0
    self.a_lead_filt = FirstOrderFilter(0.0, 0.35, self.dt)
    self.a_lead_fast = 0.0
    self.a_lead_peak = 0.0
    self.lead_age = 0.0
    self._prev_d_rel = 1e3
    self.curve_exit_timer = 0.0

  def reset(self, init_a: float = 0.0, *, clear_lead: bool = True) -> None:
    self.prev_a = _safe_float(init_a, 0.0)
    self.curve_exit_timer = 0.0
    if clear_lead:
      self.a_lead_filt.x = 0.0
      self.a_lead_fast = 0.0
      self.a_lead_peak = 0.0
      self.lead_age = 0.0
      self._prev_d_rel = 1e3

  def update_lead_filter(self, lead_status: bool, a_lead: float, d_rel: float) -> None:
    if lead_status:
      d_safe = max(0.0, _safe_float(d_rel, 1e3))
      a_safe = _safe_float(a_lead, 0.0)
      if self.lead_age == 0.0 or abs(d_safe - self._prev_d_rel) > 6.0:
        self.a_lead_filt.x = a_safe
        self.a_lead_fast = a_safe
        self.a_lead_peak = max(0.0, a_safe)
        self.lead_age = self.dt
      else:
        self.a_lead_filt.update(a_safe)
        tau = 0.09 if a_safe < self.a_lead_fast else 0.25
        alpha = self.dt / (tau + self.dt)
        self.a_lead_fast += alpha * (a_safe - self.a_lead_fast)
        self.a_lead_peak = max(0.0, a_safe, self.a_lead_peak - 0.35 * self.dt)
        self.lead_age += self.dt
      self._prev_d_rel = d_safe
    else:
      self.a_lead_filt.x = 0.0
      self.a_lead_fast = 0.0
      self.a_lead_peak = 0.0
      self.lead_age = 0.0
      self._prev_d_rel = 1e3

  def shape(
    self,
    *,
    a_raw: float,
    v_ego: float,
    a_ego: float = 0.0,
    pitch: float = 0.0,
    lead_status: bool = False,
    lead_radar: bool = True,
    d_rel: float = 1e3,
    v_rel: float = 0.0,
    v_lead: float = 0.0,
    a_lead: float = 0.0,
    lead_model_prob: float = 0.0,
    t_follow: float = 1.45,
    stop_dist: float = 6.0,
    curve_offset: float = 0.0,
    should_stop: bool = False,
    fcw: bool = False,
    reset_state: bool = False,
    preserve_lead_on_reset: bool = False,
    soft_hold_active: bool = False,
    blinker_active: bool = False,
    lane_change_active: bool = False,
    traffic_stopping: bool = False,
  ) -> StockShapeResult:
    a_in = _safe_float(a_raw, 0.0)
    if reset_state or soft_hold_active:
      out = min(a_in, 0.0) if soft_hold_active else a_in
      if preserve_lead_on_reset and not soft_hold_active:
        d_reset = max(0.0, _safe_float(d_rel, 1e3)) if lead_status else 1e3
        self.update_lead_filter(lead_status, _safe_float(a_lead, 0.0), d_reset)
        self.reset(out, clear_lead=False)
      else:
        self.reset(out, clear_lead=True)
      return StockShapeResult(a_target=out, a_raw=a_in, shaped=(out != a_in))

    v_safe = max(0.0, _safe_float(v_ego, 0.0))
    v_kph = v_safe * CV.MS_TO_KPH
    pitch_safe = float(np.clip(_safe_float(pitch, 0.0), -0.25, 0.25))
    curve_decel = max(0.0, -_safe_float(curve_offset, 0.0))
    if curve_decel > 0.03:
      self.curve_exit_timer = 1.8
    else:
      self.curve_exit_timer = max(0.0, self.curve_exit_timer - self.dt)

    a_coast = -0.25
    d_safe = max(0.0, _safe_float(d_rel, 1e3)) if lead_status else 1e3
    v_rel_safe = _safe_float(v_rel, 0.0)
    v_lead_safe = max(0.0, _safe_float(v_lead, 0.0))
    t_follow_safe = max(0.5, _safe_float(t_follow, 1.45))
    stop_dist_safe = max(3.0, _safe_float(stop_dist, 6.0))
    a_lead_raw = _safe_float(a_lead, 0.0)
    self.update_lead_filter(lead_status, a_lead_raw, d_safe)
    a_lead_f = float(self.a_lead_filt.x)
    a_lead_worst = min(a_lead_f, a_lead_raw)

    if lead_status and d_safe > 0.1:
      d_desired = v_safe * t_follow_safe + stop_dist_safe
      d_headroom = d_safe - d_desired
      d_gap = d_safe - stop_dist_safe
      ttc = d_safe / max(-v_rel_safe, 0.1) if v_rel_safe < -0.1 else 999.0
      a_kin = max(-3.0, -(v_rel_safe ** 2) / (2.0 * max(0.5, d_gap))) if v_rel_safe < -0.1 else 0.0
    else:
      d_headroom = 999.0
      d_gap = 999.0
      ttc = 999.0
      a_kin = 0.0

    far_stable_lead = bool(
      lead_status and not fcw and not should_stop
      and v_kph >= 65.0 and d_safe >= 55.0 and v_lead_safe >= 10.0
      and ttc >= 5.5 and a_lead_worst > -1.8
    )
    far_soft_exempt = bool(
      far_stable_lead and d_safe >= 65.0 and ttc >= 6.5
      and v_lead_safe >= 12.0 and a_lead_worst > -1.0 and v_rel_safe > -9.5
    )
    mid_stable_lead = bool(
      lead_status and not fcw and not should_stop
      and pitch_safe >= -0.025
      and v_kph >= 55.0 and 24.0 <= d_safe < 72.0
      and v_lead_safe >= 8.0
      and ttc >= 2.8 and a_lead_worst > -1.35
      and -12.5 < v_rel_safe < -1.5
    )
    mid_soft_exempt = bool(
      mid_stable_lead and ttc >= 3.0 and a_lead_worst > -1.35 and v_lead_safe >= 9.0
    )
    hard_emergency = bool(
      fcw or should_stop or (a_in < -2.30 and not far_soft_exempt and not mid_soft_exempt)
      or (lead_status and ttc < 2.2)
    )
    close_braking = bool(lead_status and d_gap < 2.5 and (a_in < -0.20 or v_rel_safe < -0.30))
    is_urgent = bool(
      fcw or should_stop or (a_in < -1.85 and not far_soft_exempt and not mid_soft_exempt)
      or close_braking or (lead_status and ttc < 3.0)
    )

    if hard_emergency:
      self.prev_a = a_in
      return StockShapeResult(a_target=a_in, a_raw=a_in, shaped=False)

    target = a_in
    shaped = False
    stop_flared = False
    lead_anticipated = False
    prev_before = self.prev_a

    # 1a) Lead accel-drop throttle cut & early low-speed decel-onset preparation
    a_lead_fast = float(self.a_lead_fast)
    a_lead_peak = float(self.a_lead_peak)
    if (lead_status and lead_radar and not (blinker_active or lane_change_active)
        and self.lead_age >= 0.15 and 3.0 <= v_kph <= 42.0 and 4.0 < d_safe < 26.0
        and d_headroom < 5.5 and v_rel_safe < 0.55
        and a_lead_peak > 0.30 and (a_lead_peak - a_lead_fast) > 0.35 and a_lead_fast < 0.25):
      drop = a_lead_peak - a_lead_fast
      w_drop = float(np.clip(np.interp(drop, [0.35, 0.70], [0.0, 1.0]), 0.0, 1.0))
      w_al = float(np.clip(np.interp(a_lead_fast, [0.0, 0.25], [1.0, 0.0]), 0.0, 1.0))
      w_hr = float(np.clip(np.interp(d_headroom, [-1.5, 2.5, 5.5], [1.0, 0.85, 0.0]), 0.0, 1.0))
      w_vr = float(np.clip(np.interp(v_rel_safe, [-0.20, 0.45], [1.0, 0.35]), 0.0, 1.0))
      w_v = float(np.clip(np.interp(v_kph, [3.0, 6.0, 36.0, 42.0], [0.0, 1.0, 1.0, 0.0]), 0.0, 1.0))
      w_cut = w_drop * w_al * w_hr * w_vr * w_v
      if w_cut > 0.05:
        a_cut_raw = float(np.clip(0.70 * min(0.0, a_lead_fast) - 0.20 * max(0.0, -v_rel_safe), -0.60, 0.0))
        a_cut_target = target + w_cut * (a_cut_raw - target)
        a_cut_target = max(a_cut_target, min(a_in, prev_before - 3.2 * self.dt))
        if target > a_cut_target:
          target = a_cut_target
          shaped = True
          lead_anticipated = True

    if (lead_status and lead_radar and not (blinker_active or lane_change_active)
        and self.lead_age >= 0.15 and 4.0 <= v_kph <= 42.0 and 4.0 < d_safe < 32.0
        and d_headroom < 5.5 and a_lead_fast < -0.28 and v_rel_safe < 0.10):
      al_w = float(np.clip(np.interp(-a_lead_fast, [0.28, 1.10], [0.0, 1.0]), 0.0, 1.0))
      vr_w = float(np.clip(np.interp(-v_rel_safe, [-0.10, 1.40], [0.25, 1.0]), 0.0, 1.0))
      hr_w = float(np.clip(np.interp(d_headroom, [-3.0, 2.0, 5.5], [1.0, 0.70, 0.0]), 0.0, 1.0))
      v_w = float(np.clip(np.interp(v_kph, [4.0, 8.0, 36.0, 42.0], [0.35, 1.0, 1.0, 0.0]), 0.0, 1.0))
      w_dec = al_w * vr_w * hr_w * v_w
      if w_dec > 0.06:
        a_prep_raw = float(np.clip(-0.15 + 0.60 * (a_lead_fast + 0.20) * vr_w - 0.15 * max(0.0, -v_rel_safe), -1.05, -0.15))
        a_prep_target = target + w_dec * (a_prep_raw - target)
        a_prep_target = max(a_prep_target, min(a_in, prev_before - 2.8 * self.dt))
        if target > a_prep_target:
          target = a_prep_target
          shaped = True
          lead_anticipated = True

    # 1) Early lead-deceleration anticipation (#2a)
    a_lead_hi = min(a_lead_f, a_lead_fast) if self.lead_age >= 0.15 else a_lead_f
    hard_lead_brake = bool(self.lead_age >= 0.15 and a_lead_fast < -1.20)
    hi_hr_max = float(np.interp(-a_lead_fast, [1.20, 2.20], [5.0, 16.0])) if hard_lead_brake else 5.0
    if (lead_status and lead_radar and not (blinker_active or lane_change_active)
        and v_kph >= 25.0 and d_safe > 8.0 and d_safe < max(55.0, v_safe * 2.8)
        and a_lead_hi < -0.55 and d_headroom < hi_hr_max
        and (v_rel_safe < -0.65 or (v_rel_safe < -0.25 and a_lead_hi < -1.10)
             or (self.lead_age >= 0.15 and a_lead_fast < -1.50 and v_rel_safe < -0.10))):
      al_w = float(np.clip(np.interp(-a_lead_hi, [0.55, 1.45], [0.0, 1.0]), 0.0, 1.0))
      vr_lo = 0.10 if (self.lead_age >= 0.15 and a_lead_fast < -1.50) else 0.25
      vr_w = float(np.clip(np.interp(-v_rel_safe, [vr_lo, 2.20], [0.20, 1.0]), 0.0, 1.0))
      hr_w = float(np.clip(np.interp(d_headroom, [-6.0, 1.0, hi_hr_max], [1.0, 0.70, 0.0]), 0.0, 1.0))
      if al_w * hr_w > 0.08:
        antic_a = float(np.clip(
          a_coast + 0.65 * (a_lead_hi + 0.45) * hr_w * vr_w - 0.18 * max(0.0, -v_rel_safe - 0.8) * hr_w,
          -1.35,
          a_coast,
        ))
        early_lead = a_coast * (1.0 - al_w) + antic_a * al_w
        if target > early_lead:
          target = early_lead
          shaped = True
          lead_anticipated = True
    elif (lead_status and lead_radar and not (blinker_active or lane_change_active)
          and 10.0 <= v_kph < 25.0 and 5.0 < d_safe < 35.0
          and a_lead_f < -0.60 and d_headroom < 4.5
          and (v_rel_safe < -0.45 or (v_rel_safe < -0.15 and a_lead_f < -1.05))):
      al_w = float(np.clip(np.interp(-a_lead_f, [0.60, 1.50], [0.0, 1.0]), 0.0, 1.0))
      vr_w = float(np.clip(np.interp(-v_rel_safe, [0.15, 1.80], [0.25, 1.0]), 0.0, 1.0))
      hr_w = float(np.clip(np.interp(d_headroom, [-4.0, 1.5, 4.5], [1.0, 0.65, 0.0]), 0.0, 1.0))
      v_w = float(np.clip(np.interp(v_kph, [10.0, 16.0], [0.35, 1.0]), 0.0, 1.0))
      if al_w * hr_w * v_w > 0.08:
        antic_low = float(np.clip(
          -0.20 + 0.55 * (a_lead_f + 0.50) * hr_w * vr_w,
          -0.85,
          -0.20,
        ))
        early_low = -0.20 * (1.0 - al_w * v_w) + antic_low * (al_w * v_w)
        if target > early_low:
          target = early_low
          shaped = True
          lead_anticipated = True

    # 1b) Low-speed stopped/very-slow lead early kinematic approach (20..46 km/h radar, 18..50 km/h high-prob vision)
    if (lead_status and lead_radar and not (blinker_active or lane_change_active)
        and 20.0 <= v_kph <= 46.0 and v_lead_safe < 1.4 and v_rel_safe < -2.6
        and 10.0 < d_safe < 50.0):
      w_1b = (
        float(np.interp(v_kph, [20.0, 26.0, 42.0, 46.0], [0.0, 1.0, 1.0, 0.0]))
        * float(np.interp(-v_rel_safe, [2.6, 3.8], [0.0, 1.0]))
        * float(np.interp(v_lead_safe, [0.8, 1.4], [1.0, 0.0]))
      )
      if w_1b > 0.05:
        d_avail = max(4.0, d_safe - stop_dist_safe)
        a_req_kin = -(v_safe ** 2) / (2.0 * d_avail)
        dh_extra = float(np.clip((-pitch_safe - 0.02) * 4.0, 0.0, 0.30)) if pitch_safe < -0.02 else 0.0
        a_early_raw = a_req_kin * 1.15 - dh_extra
        if a_early_raw < -0.60:
          a_early_stop = float(np.clip(a_early_raw, -1.35, -0.55))
          if target > a_early_stop:
            a_1b_blended = target + w_1b * (a_early_stop - target)
            if a_1b_blended < min(prev_before, -0.55):
              a_1b_blended = min(a_in, max(a_1b_blended, min(prev_before, -0.55) - 2.5 * self.dt))
            if target > a_1b_blended:
              target = a_1b_blended
              shaped = True
              lead_anticipated = True
    elif (lead_status and not lead_radar and _safe_float(lead_model_prob, 0.0) >= 0.75
          and not (blinker_active or lane_change_active)
          and 18.0 <= v_kph <= 50.0 and v_lead_safe < 2.5 and v_rel_safe < -4.0
          and 15.0 < d_safe < 62.0):
      d_avail = max(6.0, d_safe - stop_dist_safe)
      a_req_vis = -(v_rel_safe ** 2) / (2.0 * d_avail) * 0.90
      dh_extra = float(np.clip((-pitch_safe - 0.02) * 3.5, 0.0, 0.25)) if pitch_safe < -0.02 else 0.0
      a_early_raw = a_req_vis - dh_extra
      if a_early_raw < -0.45:
        a_early_vis = float(np.clip(a_early_raw, -1.10, -0.45))
        if a_early_vis < min(prev_before, -0.45):
          a_early_vis = min(a_in, max(a_early_vis, min(prev_before, -0.45) - 2.5 * self.dt))
        if target > a_early_vis:
          target = a_early_vis
          shaped = True
          lead_anticipated = True

    # 1c) Close low-speed lead closing guard (smoothly blended to avoid 4 kph cliff / 2-stage stop bounce)
    if (lead_status and lead_radar and not (blinker_active or lane_change_active)
        and 2.5 < v_kph < 22.0 and 4.2 < d_safe < 10.5 and v_rel_safe < -0.40 and d_gap < 4.5):
      w_v1c = float(np.interp(v_kph, [2.5, 6.0, 19.0, 22.0], [0.0, 1.0, 1.0, 0.0]))
      w_vr1c = float(np.interp(-v_rel_safe, [0.40, 0.65], [0.0, 1.0]))
      w_dg1c = float(np.interp(d_gap, [3.2, 4.5], [1.0, 0.0]))
      w_d1c = float(np.interp(d_safe, [4.2, 4.8, 9.5, 10.5], [0.0, 1.0, 1.0, 0.0]))
      w_1c = w_v1c * w_vr1c * w_dg1c * w_d1c
      if w_1c > 0.05:
        a_close_raw = float(np.clip(a_kin * 1.05 - 0.12, -1.20, -0.35))
        a_close_floor = target + w_1c * (a_close_raw - target)
        a_close_floor = max(a_close_floor, min(a_in, prev_before - 2.6 * self.dt))
        if target > a_close_floor:
          target = a_close_floor
          shaped = True
          lead_anticipated = True

    # 2) Sudden lead-acquisition / lane-change shock damper (#2b)
    if lead_status and not is_urgent and pitch_safe >= -0.02 and target < -0.55 and v_safe > 8.0 and v_lead_safe > 3.0:
      if lane_change_active and ttc >= 4.5 and d_gap > 6.0 and a_kin > -0.95 and a_lead_worst > -0.60:
        lc_floor = max(min(a_kin * 1.20 - 0.15, a_coast), -1.25)
        if target < lc_floor:
          target = lc_floor
          shaped = True
      if (self.lead_age < 0.7 and d_gap > 8.0 and ttc >= 5.0 and a_kin > -0.85
          and a_lead_worst > -0.80 and v_rel_safe > -2.2 and a_in > -0.90):
        acq_floor = max(min(a_kin * 1.25 - 0.20, a_coast), -1.25)
        if target < acq_floor:
          target = acq_floor
          shaped = True

    # 2c) Far-lead kinematic deceleration envelope (prevents over-braking at 55-110m on stable closing leads)
    if far_stable_lead and target < -0.45 and v_rel_safe < -0.5:
      d_close_avail = max(8.0, d_safe - (v_lead_safe * t_follow_safe + stop_dist_safe))
      a_kin_match = -(v_rel_safe ** 2) / (2.0 * d_close_avail)
      far_floor = max(-1.60, min(a_kin_match * 1.35 + 0.55 * min(0.0, a_lead_worst) - 0.20, -0.45))
      w_d = float(np.clip(np.interp(d_safe, [55.0, 75.0], [0.0, 1.0]), 0.0, 1.0))
      w_ttc = float(np.clip(np.interp(ttc, [5.5, 8.0], [0.0, 1.0]), 0.0, 1.0))
      w_lead = float(np.clip(np.interp(-a_lead_worst, [1.0, 1.8], [1.0, 0.0]), 0.0, 1.0))
      eff_w = w_d * w_ttc * w_lead
      if eff_w > 0.0 and target < far_floor:
        target = target + eff_w * (far_floor - target)
        shaped = True

    # 2d) Mid-range steady-lead kinematic envelope (prevents -3.8..-4.0 MPC DANGER_ZONE panic
    # brakes on steady-cruising slower leads at 24..72m while preserving all emergency brakes)
    if mid_stable_lead and target < -1.40:
      d_mid_avail = max(6.0, d_safe - (0.60 * v_lead_safe * t_follow_safe + stop_dist_safe))
      a_kin_mid = -(v_rel_safe ** 2) / (2.0 * d_mid_avail)
      mid_floor = min(a_kin_mid * 1.10 + 0.45 * min(0.0, a_lead_worst) - 0.15, -1.40)
      mid_floor = min(mid_floor, a_kin * 1.35)
      w_v = float(np.clip(np.interp(v_kph, [55.0, 66.0], [0.0, 1.0]), 0.0, 1.0))
      w_d = (
        float(np.clip(np.interp(d_safe, [24.0, 29.0], [0.0, 1.0]), 0.0, 1.0))
        * float(np.clip(np.interp(d_safe, [58.0, 72.0], [1.0, 0.0]), 0.0, 1.0))
      )
      w_ttc = float(np.clip(np.interp(ttc, [2.8, 3.4], [0.0, 1.0]), 0.0, 1.0))
      w_lead = float(np.clip(np.interp(-a_lead_worst, [0.85, 1.35], [1.0, 0.0]), 0.0, 1.0))
      w_vl = float(np.clip(np.interp(v_lead_safe, [8.0, 10.5], [0.0, 1.0]), 0.0, 1.0))
      eff_w = w_v * w_d * w_ttc * w_lead * w_vl
      if eff_w > 0.0 and target < mid_floor:
        target = target + eff_w * (mid_floor - target)
        shaped = True

    # 3) Final-stop comfort flare ("limousine stop", #3c)
    # Disabled during traffic-light stops, steep downhills (pitch < -0.035),
    # close bumper gaps (d < 3.4m), and far lead distances (d > 7.5m).
    if (lead_status and not traffic_stopping and not fcw and not should_stop and ttc >= 2.5
        and 0.18 < v_safe < 2.0 and target < -0.26
        and -0.035 <= pitch_safe < 0.055 and 3.4 <= d_safe <= 7.5):
      grade_w = float(np.interp(pitch_safe, [-0.035, -0.01, 0.0, 0.03, 0.055], [0.25, 0.70, 0.85, 0.55, 0.0]))
      v_flare_w = float(np.clip(np.interp(v_safe, [0.4, 1.5, 2.0], [1.0, 0.70, 0.0]), 0.0, 1.0))
      dh_ref = float(np.clip((-pitch_safe) * 12.0, 0.0, 0.45)) if pitch_safe < 0.0 else 0.0
      stop_ref = float(np.interp(v_safe, [0.3, 2.0], [3.1, 3.8])) + dh_ref
      d_stop_margin = d_safe - stop_ref
      if grade_w * v_flare_w > 0.0 and d_stop_margin > 0.45 and v_rel_safe > -2.5:
        a_req_stop = -(v_safe ** 2) / (2.0 * d_stop_margin)
        if a_req_stop > target + 0.08:
          flare_target = max(target, min(a_req_stop - 0.14, -0.26))
          target = target + (grade_w * v_flare_w) * (flare_target - target)
          shaped = True
          stop_flared = True

    # 3a) Bumper-only close-creep guard: prevent sliding inside 2.8m behind a stopped lead
    if (lead_status and not fcw and d_safe < 2.8 and v_lead_safe < 0.4
        and 0.10 < v_safe < 1.8 and target > -0.60):
      target = min(target, -0.60)
      shaped = True

    # 3b) Gentle uphill departure feedforward (>2.5% uphill launch only; hands off to LongControl uh_ff above 8..14 kph)
    uh_w = 0.0
    v_uh_fade = 0.0
    if not fcw and not should_stop and pitch_safe > 0.025 and v_kph < 14.0 and target > 0.15:
      uh_w = float(np.clip(np.interp(pitch_safe, [0.025, 0.08], [0.0, 1.0]), 0.0, 1.0))
      v_uh_fade = float(np.clip(np.interp(v_kph, [8.0, 14.0], [1.0, 0.0]), 0.0, 1.0))
      if uh_w * v_uh_fade > 0.0:
        target += 0.18 * uh_w * v_uh_fade
        shaped = True

    depart_catchup_w = 0.0
    if (lead_status and lead_radar and not (blinker_active or lane_change_active)
        and not lead_anticipated and v_kph < 22.0 and d_safe > 3.2
        and v_rel_safe > 0.50 and a_lead_fast > 0.25):
      depart_catchup_w = float(
        np.clip(np.interp(v_rel_safe, [0.50, 1.00], [0.0, 1.0]), 0.0, 1.0)
        * np.clip(np.interp(a_lead_fast, [0.25, 0.60], [0.0, 1.0]), 0.0, 1.0)
        * np.clip(np.interp(v_kph, [16.0, 22.0], [1.0, 0.0]), 0.0, 1.0)
      )

    # 4) Low-speed traffic creep accel cap (trim 1st-gear surge, open 12..35 kph shift band)
    if not fcw and not should_stop and lead_status and d_safe < 36.0 and v_kph < 45.0 and target > 0.0:
      cap = float(np.interp(v_kph, [0.0, 6.0, 12.0, 22.0, 35.0, 48.0], [1.05, 1.15, 1.38, 1.42, 1.38, 1.45]))
      w_d = float(np.clip(np.interp(d_safe, [24.0, 36.0], [1.0, 0.0]), 0.0, 1.0))
      w_v = float(np.clip(np.interp(v_kph, [35.0, 45.0], [1.0, 0.0]), 0.0, 1.0))
      eff_w = w_d * w_v
      eff_cap = target * (1.0 - eff_w) + min(target, cap) * eff_w
      if eff_cap < target:
        target = eff_cap
        shaped = True

    # 5) S-curve asymmetric jerk limiter (#4)
    depart_onset = float(np.clip(np.interp(prev_before, [0.04, 0.12], [0.0, 1.0]), 0.0, 1.0))
    eff_depart_w = depart_catchup_w * depart_onset
    if not is_urgent:
      if target > prev_before:
        if prev_before < -0.35:
          if not lead_status:
            if prev_before < -1.50 and target > prev_before + 0.50 and v_kph >= 45.0:
              hi_rel_w = float(np.clip(np.interp(v_kph, [45.0, 60.0], [0.0, 1.0]), 0.0, 1.0))
              release_rate = 4.50 + hi_rel_w * (12.0 - 4.50)
            elif prev_before < -0.50 and target > prev_before + 0.50 and v_kph >= 45.0:
              hi_rel_w = float(np.clip(np.interp(v_kph, [45.0, 60.0], [0.0, 1.0]), 0.0, 1.0))
              release_rate = 4.50 + hi_rel_w * (6.50 - 4.50)
            else:
              release_rate = 4.50
          elif target > prev_before + 0.50:
            release_rate = 3.20
          else:
            release_rate = 2.40
          if pitch_safe < -0.025 and lead_status and target < -0.05:
            release_rate = min(release_rate, 1.40)
          if lead_status and v_kph < 30.0 and target < -0.05 and (
            v_rel_safe < -0.30 or a_lead_f < -0.45 or (v_lead_safe < 0.5 and d_safe < 10.0)
          ):
            release_rate = min(release_rate, 1.10)
          new_t = min(target, prev_before + release_rate * self.dt)
          if prev_before < -0.15 and new_t > 0.05 and target > 0.05:
            new_t = 0.05
        else:
          if lead_status and d_safe < 45.0:
            if v_kph < 12.0 and v_rel_safe > 0.35:
              base_up = float(np.interp(v_kph, [0.0, 5.0, 12.0], [1.45, 1.25, 1.05]))
            else:
              base_up = float(np.interp(v_kph, [5.0, 18.0, 35.0, 55.0], [1.10, 0.98, 0.85, 0.75]))
            if eff_depart_w > 0.0:
              depart_up = float(np.interp(v_kph, [0.0, 8.0, 22.0], [1.80, 1.60, 1.35]))
              base_up += eff_depart_w * max(0.0, depart_up - base_up)
          else:
            base_up = float(np.interp(v_kph, [10.0, 30.0, 60.0, 100.0], [1.35, 1.05, 0.80, 0.65]))
          base_up += 0.25 * uh_w * v_uh_fade
          if pitch_safe < -0.025 and lead_status and d_safe < 30.0:
            base_up *= float(np.interp(-pitch_safe, [0.025, 0.06], [1.0, 0.70]))
          if self.curve_exit_timer > 0.0:
            exit_cap = float(np.interp(self.curve_exit_timer, [0.0, 1.8], [base_up, 0.60]))
            base_up = min(base_up, exit_cap)
          if lead_status and d_safe < 35.0 and v_kph < 35.0 and -0.10 <= prev_before <= 0.40:
            low_scale = float(np.interp(prev_before, [-0.10, 0.15, 0.40], [0.70, 0.85, 1.0]))
            base_up *= low_scale + eff_depart_w * (1.0 - low_scale)
          elif -0.10 <= prev_before <= 0.45:
            base_up *= float(np.interp(prev_before, [-0.10, 0.15, 0.45], [0.55, 0.72, 1.0]))
          new_t = min(target, prev_before + base_up * self.dt)
        if new_t != target:
          target = new_t
          shaped = True
      elif target < prev_before:
        # Never delay throttle lift-off or braking in urban traffic (< 45 km/h),
        # on downhills (pitch < -0.02), behind close/braking leads, or in steep curves.
        allow_down_smooth = bool(
          pitch_safe >= -0.02
          and v_kph >= 45.0
          and (
            (far_stable_lead and d_safe >= 65.0 and ttc >= 7.0 and a_lead_worst > -1.0)
            or (lead_status and self.lead_age < 0.7 and d_gap > 10.0 and ttc >= 5.0
                and a_kin > -0.85 and a_lead_worst > -0.85)
            or (not lead_status and curve_decel <= 0.45)
          )
        )
        if allow_down_smooth:
          if far_stable_lead and d_safe >= 65.0 and ttc >= 7.0 and a_lead_worst > -1.0:
            max_down = 1.15
          elif lead_status and self.lead_age < 0.7 and d_gap > 10.0 and ttc >= 5.0:
            max_down = 1.20
          else:
            max_down = 1.50
          if prev_before > 0.0:
            max_down = max(max_down, 3.00)
          new_t = max(target, prev_before - max_down * self.dt)
          if new_t != target:
            target = new_t
            shaped = True

    self.prev_a = float(target)
    return StockShapeResult(
      a_target=float(target),
      a_raw=a_in,
      shaped=shaped,
      stop_flared=stop_flared,
      lead_anticipated=lead_anticipated,
    )
