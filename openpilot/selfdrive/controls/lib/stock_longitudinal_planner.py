"""openpilot 1.0 Autospeed longitudinal planner with Option B Korean camera/bump upper cap."""

from __future__ import annotations

import math
import numpy as np

from openpilot.cereal import log
import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MAX, ACCEL_MIN
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.selfdrive.carrot.carrot_man_input import get_carrot_man
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.stock_accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.stock_comfort_shaper import StockComfortShaper
from openpilot.selfdrive.controls.lib.stock_curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.stock_long_mpc import LongitudinalPlanSource, StockLongitudinalMpc
from openpilot.selfdrive.modeld.constants import ModelConstants

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0.0, 10.0, 25.0, 40.0]
A_CRUISE_MIN = -0.5
A_FORCE_DECEL_MIN = -1.2
MIN_STABLE_DELAY = 0.3
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]
DEFAULT_CAMERA_BUMP_DECEL_RATE = 1.2

# Option B Hybrid: cap vCruise ONLY for speed cameras, average-speed zones, bumps, and school zones.
# Curves, turns (route/vturn/hda_curve/hda_ramp), and road-limit fallbacks are left to Scarab + 1.0 Autospeed.
CAMERA_BUMP_DESIRED_SOURCES = frozenset({
  "cam",
  "section",
  "police",
  "waze",
  "bump",
  "hda",
  "hda_section",
  "hda_bump",
  "school",
})
RAMP_DESIRED_SOURCES = frozenset({"hda_ramp"})


def stock_should_stop(v_ego: float, a_target: float, *, v_ego_stopping: float = 0.3, radar_lead=None) -> bool:
  if radar_lead is not None and bool(getattr(radar_lead, "status", False)):
    d_rel = float(getattr(radar_lead, "dRel", 999.0))
    v_lead = float(getattr(radar_lead, "vLead", 999.0))
    if math.isfinite(d_rel) and math.isfinite(v_lead):
      if d_rel <= 2.8 and v_lead < 0.55:
        return bool(v_ego < 0.65 and a_target < 0.1)
      if d_rel <= 4.8 and v_lead < 0.55:
        return bool(v_ego < 0.38 and a_target < 0.1)
      return bool(v_ego < 0.30 and v_lead < 0.45 and a_target < 0.1)
  v_stop = float(v_ego_stopping) if math.isfinite(v_ego_stopping) else 0.3
  v_stop = min(max(0.3, v_stop), 0.35)
  return bool(v_ego < v_stop and a_target < 0.1)


def stock_get_accel_from_plan(speeds, accels, t_idxs, action_t: float = DT_MDL) -> float:
  if len(speeds) == len(t_idxs) and action_t > 0.0:
    v_now = float(speeds[0])
    a_now = float(accels[0])
    if action_t < MIN_STABLE_DELAY:
      v_target = v_now + (action_t / MIN_STABLE_DELAY) * (float(np.interp(MIN_STABLE_DELAY, t_idxs, speeds)) - v_now)
    else:
      v_target = float(np.interp(action_t, t_idxs, speeds))
    return float(2.0 * (v_target - v_now) / action_t - a_now)
  return 0.0


def get_cruise_accel(v_cruise: float, v_ego: float, a_cruise_prev: float, a_target_prev: float, dt: float,
                     a_min: float = A_CRUISE_MIN) -> float:
  target_accel = np.clip(v_cruise - v_ego, a_min, ACCEL_MAX)
  j_cruise = float(np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS))
  return float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))


def get_camera_bump_cruise_accel(v_cruise: float, v_ego: float, a_cruise_prev: float, a_target_prev: float, dt: float,
                                 decel_rate: float, cam_cap_age: float, pitch: float = 0.0) -> float:
  """Soft S-curve coast-first camera/bump deceleration onset that ramps smoothly to configured decel_rate."""
  v_err = v_cruise - v_ego
  if v_err >= 0.0:
    return get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=-decel_rate)

  overspeed = -v_err
  pitch_safe = float(pitch) if math.isfinite(float(pitch)) else 0.0
  dh_w = float(np.clip(np.interp(-pitch_safe, [0.025, 0.08], [0.0, 1.0]), 0.0, 1.0)) if pitch_safe < -0.025 else 0.0
  eff_decel_rate = min(2.0, decel_rate + 0.18 * dh_w)

  p_gain = float(np.interp(overspeed, [0.0, 2.0, 4.5, 8.0], [0.55, 0.65, 0.80, 1.00])) * (1.0 + 0.20 * dh_w)
  urg = float(np.interp(overspeed, [4.5, 7.5], [0.0, 1.0]))
  onset_frac = max(urg, float(np.interp(cam_cap_age, [0.0, 0.6, 1.4], [0.35, 0.65, 1.0])))
  if dh_w > 0.0:
    onset_frac = max(onset_frac, 0.35 + 0.30 * dh_w)
  a_min_eff = -min(eff_decel_rate, max(0.40, eff_decel_rate * onset_frac))

  j_cruise = float(np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS))
  j_down = j_cruise
  if cam_cap_age < 1.4 and min(a_cruise_prev, a_target_prev) > -0.45:
    j_soft = float(np.interp(cam_cap_age, [0.0, 0.8, 1.4], [0.42, 0.60, j_down]))
    j_down = j_soft + urg * (j_down - j_soft)

  target_accel = np.clip(v_err * p_gain, a_min_eff, ACCEL_MAX)
  return float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_down * dt, a_cruise_prev + j_cruise * dt))


def get_camera_bump_speed_cap_kph(sm, base_v_cruise_kph: float, *, allow_hda_ramp: bool = False) -> tuple[float, bool, str]:
  """Return (effective_v_cruise_kph, is_capped, source) applying Korean camera/bump caps (and optional hda_ramp)."""
  base = float(base_v_cruise_kph)
  try:
    carrot_man = get_carrot_man(sm)
  except Exception:
    carrot_man = None
  if carrot_man is None:
    return base, False, ""
  source = str(getattr(carrot_man, "desiredSource", "") or "").strip()
  desired_kph = float(getattr(carrot_man, "desiredSpeed", 0.0) or 0.0)
  allowed = (source in CAMERA_BUMP_DESIRED_SOURCES) or (allow_hda_ramp and source in RAMP_DESIRED_SOURCES)
  if allowed and 0.0 < desired_kph < base:
    return desired_kph, True, source
  return base, False, ""


def _read_allow_hda_ramp(params: Params | None) -> bool:
  if params is None:
    return False
  get_bool = getattr(params, "get_bool", None)
  if callable(get_bool):
    try:
      return bool(get_bool("VehicleNaviRampCurveControl"))
    except Exception:
      return False
  return False


def _read_camera_bump_decel_rate(params: Params | None) -> float:
  try:
    raw = int(params.get_int("AutoNaviSpeedDecelRate")) if params is not None else 0
  except Exception:
    raw = 0
  if raw <= 0:
    return DEFAULT_CAMERA_BUMP_DECEL_RATE
  return float(np.clip(raw * 0.01, 0.8, 2.0))


def _read_live_roll(sm) -> float:
  try:
    seen_ok = not hasattr(sm, "seen") or bool(sm.seen.get("liveParameters", False))
    valid_ok = not hasattr(sm, "valid") or bool(sm.valid.get("liveParameters", False))
    if not (seen_ok and valid_ok):
      return 0.0
    lp = sm["liveParameters"]
    if not bool(getattr(lp, "valid", True)):
      return 0.0
    roll = float(getattr(lp, "roll", 0.0))
    return roll if np.isfinite(roll) else 0.0
  except (KeyError, TypeError, AttributeError):
    return 0.0


def _read_live_pitch(sm) -> float:
  try:
    seen_ok = not hasattr(sm, "seen") or bool(sm.seen.get("carControl", False))
    valid_ok = not hasattr(sm, "valid") or bool(sm.valid.get("carControl", False))
    if seen_ok and valid_ok:
      cc = sm["carControl"]
      orient = getattr(cc, "orientationNED", None)
      if orient is not None and len(orient) == 3:
        pitch = float(orient[1])
        if np.isfinite(pitch):
          return pitch
  except (KeyError, TypeError, AttributeError):
    pass
  try:
    seen_ok = not hasattr(sm, "seen") or bool(sm.seen.get("liveLocationKalman", False))
    valid_ok = not hasattr(sm, "valid") or bool(sm.valid.get("liveLocationKalman", False))
    if seen_ok and valid_ok:
      llk = sm["liveLocationKalman"]
      orient = getattr(llk, "orientationNED", None)
      vals = getattr(orient, "value", None)
      if vals is not None and len(vals) >= 2:
        pitch = float(vals[1])
        if np.isfinite(pitch):
          return pitch
  except (KeyError, TypeError, AttributeError):
    pass
  return 0.0


class StockTrafficStateObserver:
  """Pure visualization observer emitting HUD trafficState (0=off, 1=red, 2=green) with zero control impact."""

  def __init__(self, dt: float = DT_MDL):
    self.dt = max(1e-3, float(dt))
    self.state = 0
    self._red_on_t = 0.0
    self._red_off_t = 0.0
    self._green_t = 0.0
    self._reached_slow = False

  def reset(self) -> None:
    self.state = 0
    self._red_on_t = 0.0
    self._red_off_t = 0.0
    self._green_t = 0.0
    self._reached_slow = False

  def update(
    self,
    *,
    source,
    e2e_accel: float,
    e2e_should_stop: bool,
    v_ego: float,
    output_a_target: float,
    lead_status: bool,
    d_rel: float,
    camera_bump_capped: bool,
    curve_offset: float,
    lat_accel: float,
    reset_state: bool = False,
  ) -> int:
    if reset_state:
      self.reset()
      return 0

    non_signal = bool(
      camera_bump_capped
      or curve_offset <= -0.15
      or lat_accel >= 0.80
      or (lead_status and d_rel <= 12.0 and not (v_ego < 1.0 and e2e_should_stop))
    )
    e2e_red_cond = (
      source in (LongitudinalPlanSource.e2e, "e2e")
      and not non_signal
      and (e2e_should_stop or (e2e_accel <= -0.65 and v_ego < 18.0))
    )
    hold_stopped = (v_ego < 0.5) and (e2e_should_stop or output_a_target < 0.05)

    if self.state == 2:
      self._green_t -= self.dt
      if e2e_red_cond:
        self._green_t = 0.0
        self._red_on_t += self.dt
        if self._red_on_t >= 0.25:
          self.state = 1
          self._red_off_t = 0.0
          self._reached_slow = v_ego < 3.0
      elif self._green_t <= 0.0:
        self.state = 0
      return self.state

    if self.state == 1:
      if v_ego < 3.0:
        self._reached_slow = True
      if self._reached_slow and not e2e_should_stop and e2e_accel >= 0.20:
        self.state = 2
        self._green_t = 2.0
        self._red_on_t = 0.0
        self._red_off_t = 0.0
        self._reached_slow = False
      elif e2e_red_cond or hold_stopped:
        self._red_off_t = 0.0
      else:
        self._red_off_t += self.dt
        if self._red_off_t >= 0.25:
          self.state = 0
          self._red_on_t = 0.0
          self._red_off_t = 0.0
          self._reached_slow = False
      return self.state

    # state == 0
    if e2e_red_cond:
      self._red_on_t += self.dt
      if self._red_on_t >= 0.25:
        self.state = 1
        self._red_off_t = 0.0
        self._reached_slow = v_ego < 3.0
    else:
      self._red_on_t = max(0.0, self._red_on_t - self.dt)
    return self.state


def _map_xstate(source, should_stop: bool) -> int:
  if source in (LongitudinalPlanSource.lead0, LongitudinalPlanSource.lead1, "lead0", "lead1"):
    return 0  # XState.lead
  if should_stop:
    return 3  # XState.e2eStop
  if source in (LongitudinalPlanSource.e2e, "e2e"):
    return 2  # XState.e2eCruise
  return 1  # XState.cruise


class StockLongitudinalPlanner:
  """openpilot 1.0 official LongitudinalPlanner + Korean speed camera/bump cap."""

  def __init__(self, CP, init_v: float = 0.0, init_a: float = 0.0, dt: float = DT_MDL,
               mpc: StockLongitudinalMpc | None = None, params: Params | None = None):
    self.CP = CP
    self.dt = float(dt)
    self.mpc = mpc if mpc is not None else StockLongitudinalMpc(dt=dt)
    self.fcw = False
    self.accel_boost = AccelBoost(dt=dt)
    self.curve_speed = CurveSpeed(dt=dt)
    self.comfort_shaper = StockComfortShaper(dt=dt)
    self.traffic_observer = StockTrafficStateObserver(dt=dt)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = float(init_a)
    self.output_a_target = float(init_a)
    self.output_a_target_base = float(init_a)
    self.output_v_target_now = float(init_v)
    self.output_j_target_now = 0.0
    self.output_should_stop = False
    self.v_cruise_kph = 0.0
    self.vCluRatio = 1.0
    self.camera_bump_capped = False
    self.camera_bump_source = ""
    self._cam_cap_age = 0.0

    self._params = params if params is not None else Params()
    self._camera_bump_decel_rate = _read_camera_bump_decel_rate(self._params)
    self._allow_hda_ramp = _read_allow_hda_ramp(self._params)
    self._param_refresh_t = 0.0

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  def update(self, sm, carrot=None) -> None:
    self._param_refresh_t += self.dt
    if self._param_refresh_t >= 1.0:
      self._param_refresh_t = 0.0
      self._camera_bump_decel_rate = _read_camera_bump_decel_rate(self._params)
      self._allow_hda_ramp = _read_allow_hda_ramp(self._params)

    cs = sm["carState"]
    v_ego = float(cs.vEgo)
    personality = sm["selfdriveState"].personality
    raw_v_cruise_kph = min(float(cs.vCruise), V_CRUISE_MAX)
    v_cruise_initialized = float(cs.vCruise) != V_CRUISE_UNSET

    # Option B Hybrid: apply Carrot's speed camera / bump cap (and optional hda_ramp) onto effective v_cruise
    effective_v_cruise_kph, camera_bump_capped, cap_source = get_camera_bump_speed_cap_kph(
      sm, raw_v_cruise_kph, allow_hda_ramp=self._allow_hda_ramp,
    )
    self.camera_bump_capped = camera_bump_capped
    self.camera_bump_source = cap_source
    self.v_cruise_kph = effective_v_cruise_kph

    v_cruise = effective_v_cruise_kph * CV.KPH_TO_MS
    v_clu_ratio = float(getattr(cs, "vCluRatio", 1.0) or 1.0)
    if v_clu_ratio > 0.5:
      self.vCluRatio = v_clu_ratio
      v_cruise *= v_clu_ratio

    a_cruise_min = A_CRUISE_MIN
    if bool(sm["controlsState"].forceDecel):
      v_cruise = 0.0
      a_cruise_min = A_FORCE_DECEL_MIN
    elif camera_bump_capped:
      a_cruise_min = -self._camera_bump_decel_rate

    long_control_off = sm["controlsState"].longControlState == LongCtrlState.off
    soft_hold_active = int(getattr(cs, "softHoldActive", 0) or 0) > 0
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not bool(sm["selfdriveState"].enabled)
    reset_state = reset_state or not v_cruise_initialized or soft_hold_active

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = float(np.clip(float(cs.aEgo), ACCEL_MIN, ACCEL_MAX))
      self.output_a_target_base = self.output_a_target
      self.a_cruise = self.output_a_target
      self.accel_boost.reset()
      self.curve_speed.reset()
      self.comfort_shaper.reset(self.output_a_target)
      self.traffic_observer.reset()
      self._cam_cap_age = 0.0

    self._cam_cap_age = (self._cam_cap_age + self.dt) if (camera_bump_capped and not reset_state) else 0.0
    lead_one = sm["radarState"].leadOne
    lead_closing_or_braking = False
    if bool(getattr(lead_one, "status", False)):
      v_lead_pre = float(getattr(lead_one, "vLead", v_ego) or v_ego)
      v_rel_pre = float(getattr(lead_one, "vRel", v_lead_pre - v_ego) or (v_lead_pre - v_ego))
      a_lead_pre = float(getattr(lead_one, "aLeadK", 0.0) or 0.0)
      lead_closing_or_braking = bool(
        (math.isfinite(v_rel_pre) and v_rel_pre < -0.4)
        or (math.isfinite(a_lead_pre) and a_lead_pre < -0.6)
      )
    need_live_v = bool(self.output_a_target < -0.05 or lead_closing_or_braking)
    self.v_desired_filter.x = max(0.0, float(self.v_desired_filter.update(v_ego)))
    if need_live_v and self.v_desired_filter.x < v_ego - 0.15:
      self.v_desired_filter.x = max(self.v_desired_filter.x, v_ego - 0.15)

    roll = _read_live_roll(sm)
    pitch = _read_live_pitch(sm)
    current_curvature = float(getattr(sm["controlsState"], "curvature", 0.0) or 0.0)
    if not math.isfinite(current_curvature):
      current_curvature = 0.0
    model_v2 = sm["modelV2"]
    curve_offset = self.curve_speed.update(model_v2, roll, v_ego=v_ego, current_curvature=current_curvature)
    output_a_target_e2e_raw = float(model_v2.action.desiredAcceleration) + curve_offset
    output_should_stop_e2e = bool(model_v2.action.shouldStop)

    prev_accel_constraint = not (reset_state or bool(cs.standstill))
    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    if self.CP.openpilotLongitudinalControl:
      v_mpc = max(self.v_desired_filter.x, v_ego) if need_live_v else self.v_desired_filter.x
      self.mpc.set_cur_state(v_mpc, self.output_a_target)
      self.mpc.update(model_v2, sm["radarState"], personality=personality, e2e_accel=output_a_target_e2e_raw, pitch=pitch)
    else:
      self.mpc.set_cur_state(v_ego, float(cs.aEgo))
      self.mpc.update(None, sm["radarState"], personality=personality, e2e_accel=output_a_target_e2e_raw, pitch=pitch)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    self.fcw = self.mpc.crash_cnt > 2 and not bool(cs.standstill)
    if self.fcw:
      cloudlog.info("FCW triggered (stock 1.0 planner)")

    a_prev = self.output_a_target
    action_t = float(self.CP.longitudinalActuatorDelay) + self.dt
    v_ego_stopping = float(getattr(self.CP, "vEgoStopping", 0.3) or 0.3)
    output_a_target_mpc = stock_get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX, action_t=action_t)
    output_should_stop_mpc = stock_should_stop(
      v_ego,
      output_a_target_mpc,
      v_ego_stopping=v_ego_stopping,
      radar_lead=sm["radarState"].leadOne,
    )

    if camera_bump_capped and not bool(sm["controlsState"].forceDecel):
      self.a_cruise = get_camera_bump_cruise_accel(
        v_cruise, self.v_desired_filter.x, self.a_cruise, self.output_a_target,
        self.dt, self._camera_bump_decel_rate, self._cam_cap_age, pitch=pitch,
      )
    else:
      self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, self.output_a_target, self.dt, a_cruise_min)
    cruise_should_stop = stock_should_stop(v_ego, self.a_cruise, v_ego_stopping=v_ego_stopping, radar_lead=lead_one)

    camera_bump_suppress_boost = bool(camera_bump_capped and (v_ego >= v_cruise - 2.5))
    output_a_target_e2e = self.accel_boost.update(
      sm,
      output_a_target_e2e_raw,
      curve_offset,
      camera_bump_capped=camera_bump_suppress_boost,
      v_cruise=v_cruise,
      should_stop_e2e=output_should_stop_e2e,
      desired_follow_dist=float(self.mpc.desired_distance),
      pitch=pitch,
    )

    candidates = [
      (output_a_target_mpc, self.mpc.source, output_should_stop_mpc),
      (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop),
      (output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e),
    ]
    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    if curve_offset < -0.05 and not soft_hold_active:
      output_a_target = min(output_a_target, curve_offset)
    final_should_stop = stock_should_stop(v_ego, output_a_target, v_ego_stopping=v_ego_stopping, radar_lead=lead_one)
    self.output_should_stop = any(stop_flag for _, _, stop_flag in candidates) or final_should_stop or soft_hold_active
    if soft_hold_active:
      output_a_target = min(output_a_target, 0.0)
    lead_status = bool(getattr(lead_one, "status", False))
    lead_radar = bool(getattr(lead_one, "radar", True))
    d_rel = float(getattr(lead_one, "dRel", 1e3) or 1e3) if lead_status else 1e3
    v_lead = float(getattr(lead_one, "vLead", 0.0) or 0.0) if lead_status else 0.0
    v_rel = float(getattr(lead_one, "vRel", v_lead - v_ego) or (v_lead - v_ego)) if lead_status else 0.0
    a_lead = float(getattr(lead_one, "aLeadK", 0.0) or 0.0) if lead_status else 0.0
    blinker_active = bool(getattr(cs, "leftBlinker", False) or getattr(cs, "rightBlinker", False))
    lane_change_active = False
    meta = getattr(model_v2, "meta", None)
    if meta is not None:
      lc_state = getattr(meta, "laneChangeState", None)
      if lc_state is not None:
        try:
          lane_change_active = int(getattr(lc_state, "raw", lc_state)) in (
            int(log.LaneChangeState.preLaneChange),
            int(log.LaneChangeState.laneChangeStarting),
            int(log.LaneChangeState.laneChangeFinishing),
          )
        except (TypeError, ValueError):
          lane_change_active = str(lc_state) in ("preLaneChange", "laneChangeStarting", "laneChangeFinishing")

    self.output_a_target_base = float(np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX))
    shaped = self.comfort_shaper.shape(
      a_raw=self.output_a_target_base,
      v_ego=v_ego,
      a_ego=float(cs.aEgo),
      pitch=pitch,
      lead_status=lead_status,
      lead_radar=lead_radar,
      d_rel=d_rel,
      v_rel=v_rel,
      v_lead=v_lead,
      a_lead=a_lead,
      t_follow=float(self.mpc.t_follow),
      stop_dist=float(getattr(self.mpc, "stop_distance", 6.0) or 6.0),
      curve_offset=curve_offset,
      should_stop=self.output_should_stop,
      fcw=self.fcw,
      reset_state=reset_state,
      soft_hold_active=soft_hold_active,
      blinker_active=blinker_active,
      lane_change_active=lane_change_active,
    )
    self.output_a_target = float(np.clip(shaped.a_target, ACCEL_MIN, ACCEL_MAX))
    self.traffic_observer.update(
      source=self.mpc.source,
      e2e_accel=float(model_v2.action.desiredAcceleration),
      e2e_should_stop=output_should_stop_e2e,
      v_ego=v_ego,
      output_a_target=self.output_a_target,
      lead_status=lead_status,
      d_rel=d_rel,
      camera_bump_capped=camera_bump_capped,
      curve_offset=curve_offset,
      lat_accel=abs(current_curvature) * (v_ego ** 2),
      reset_state=reset_state,
    )

    self.v_desired_filter.x = max(0.0, self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0)
    self.output_v_target_now = float(v_ego)
    self.output_j_target_now = float((self.output_a_target - a_prev) / self.dt) if self.dt > 0.0 else 0.0

  def publish(self, sm, pm, carrot=None, *, planner_execution_time: float = 0.0, **kwargs) -> None:
    plan_send = messaging.new_message("longitudinalPlan")
    plan_send.valid = sm.all_checks(service_list=["carState", "controlsState", "selfdriveState"])

    lp = plan_send.longitudinalPlan
    lp.modelMonoTime = sm.logMonoTime["modelV2"]
    lp.deprecated.radarStateMonoTime = sm.logMonoTime["radarState"]
    lp.processingDelay = (plan_send.logMonoTime - sm.logMonoTime["modelV2"]) / 1e9
    lp.solverExecutionTime = float(self.mpc.solve_time)
    lp.plannerExecutionTime = float(planner_execution_time)
    lp.planningTrigger = "modelV2"

    lp.speeds = self.v_desired_trajectory.tolist()
    lp.accels = self.a_desired_trajectory.tolist()
    lp.jerks = self.j_desired_trajectory.tolist()

    rs = sm["radarState"]
    lp.hasLead = bool(getattr(rs.leadOne, "status", False) or getattr(rs.leadTwo, "status", False))
    lp.longitudinalPlanSource = self.mpc.source
    lp.fcw = self.fcw

    lp.aTarget = float(self.output_a_target)
    lp.aTargetBase = float(self.output_a_target_base)
    lp.vTargetNow = float(self.output_v_target_now)
    lp.jTargetNow = float(self.output_j_target_now)
    lp.shouldStop = bool(self.output_should_stop)
    lp.allowBrake = True
    lp.allowThrottle = True

    lp.aChangeCost = float(self.mpc.a_change_cost)
    lp.xState = _map_xstate(self.mpc.source, self.output_should_stop)
    lp.trafficState = int(self.traffic_observer.state)
    lp.cruiseTarget = float(self.v_cruise_kph)
    lp.tFollow = float(self.mpc.t_follow)
    lp.desiredDistance = float(self.mpc.desired_distance)
    lp.myDrivingMode = 0

    pm.send("longitudinalPlan", plan_send)
