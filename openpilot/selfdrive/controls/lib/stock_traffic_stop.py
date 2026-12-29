"""Traffic-light recognition, deceleration, stop, and hold controller for openpilot 1.0."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
import numpy as np

from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.carrot.carrot_man_input import get_carrot_man
from openpilot.selfdrive.carrot.signal_assist import departed_signal_stop
from openpilot.selfdrive.carrot.signal_road_policy import signal_detection_suspended
from openpilot.selfdrive.carrot.signal_stop_prepare import PrepareAccel, prepare_lead_blocked

TRAFFIC_STATE_OFF = 0
TRAFFIC_STATE_RED = 1
TRAFFIC_STATE_GREEN = 2

XSTATE_E2E_STOP = 3
XSTATE_E2E_STOPPED = 4
XSTATE_E2E_STOP_PREPARE = 5

CURVE_OR_BUMP_SOURCES = frozenset({"vturn", "curve", "turn", "route", "bump", "hda_bump"})
CAMERA_SOURCES = frozenset({"cam", "section", "police", "waze", "hda", "hda_section", "school"})

STOP_CONFIRM_FRAMES = 5          # 0.25s at 20 Hz
STOP_CLEAR_FRAMES = 10           # 0.50s clear before cancelling far moving stop
START_CONFIRM_S = 0.6            # 0.60s green confirmation (Mode 2)
GAS_SUPPRESS_S = 10.0            # 10s cooldown after driver gas override
GREEN_DISPLAY_S = 2.0
STOP_HOLD_SPEED_MS = 0.24        # 0.86 km/h final latch to match OP 1.0 stop_should_stop
HIGHWAY_CUTOFF_KPH = 82.0        # Zero control impact >= 82 km/h
ENTRY_STEER_LIMIT_DEG = 50.0


def _safe_float(val, default: float = 0.0) -> float:
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


@dataclass(frozen=True)
class StockTrafficDecision:
  traffic_state: int = TRAFFIC_STATE_OFF
  x_state_override: int | None = None
  a_cap: float | None = None
  force_should_stop: bool = False
  suppress_accel_boost: bool = False
  stop_distance: float = float("inf")
  prepare_active: bool = False
  reason: str = "inactive"


class StockTrafficStopController:
  """OP 1.0 traffic-light stopping controller honoring Carrot traffic/signal settings.

  Modes:
  - TrafficLightDetectMode == 0: disabled (unless SignalAssistMode > 0)
  - TrafficLightDetectMode == 1: stop & hold at red light until driver presses gas (or lead pulls away)
  - TrafficLightDetectMode == 2: stop at red light and auto-resume on confirmed green
  - SignalAssistMode >= 1: camera SignalStartGuard red hold veto at standstill
  - SignalAssistMode == 2: camera SignalStopPrepare gentle pre-deceleration while moving (requires TrafficLightDetectMode != 0)
  """

  def __init__(
    self,
    dt: float = DT_MDL,
    *,
    enable_signal_runtime: bool = True,
    start_runtime=None,
    prepare_runtime=None,
  ):
    self.dt = max(1e-3, float(dt))
    self.state = "cruise"  # "cruise" | "stopping" | "stopped"
    self.traffic_state = TRAFFIC_STATE_OFF
    self.stop_sign_count = 0
    self.clear_sign_count = 0
    self.start_sign_count = 0
    self.green_timer = 0.0
    self.gas_suppress_timer = 0.0
    self.actual_stop_distance = 0.0
    self.prev_carrot_traffic_state = 0
    self.stop_x_median_buf: deque[float] = deque(maxlen=5)
    self.stop_x_lpf = FirstOrderFilter(0.0, 0.25, self.dt, initialized=False)
    self.model_v_lpf = FirstOrderFilter(0.0, 0.25, self.dt, initialized=False)
    self.prepare_accel = PrepareAccel()
    self.prev_a_for_prepare: float | None = None

    self._start_runtime = start_runtime
    self._prepare_runtime = prepare_runtime
    if enable_signal_runtime:
      if self._start_runtime is None:
        try:
          from openpilot.selfdrive.carrot.signal_start_guard import SignalStartRuntime
          self._start_runtime = SignalStartRuntime()
        except Exception:
          self._start_runtime = None
      if self._prepare_runtime is None:
        try:
          from openpilot.selfdrive.carrot.signal_stop_prepare_runtime import SignalPrepareRuntime
          self._prepare_runtime = SignalPrepareRuntime()
        except Exception:
          self._prepare_runtime = None

  def reset(self, *, clear_suppress: bool = False) -> None:
    self.state = "cruise"
    self.traffic_state = TRAFFIC_STATE_OFF
    self.stop_sign_count = 0
    self.clear_sign_count = 0
    self.start_sign_count = 0
    self.green_timer = 0.0
    self.actual_stop_distance = 0.0
    self.prev_carrot_traffic_state = 0
    self.stop_x_median_buf.clear()
    self.stop_x_lpf.initialized = False
    self.model_v_lpf.initialized = False
    self.prev_a_for_prepare = None
    self.prepare_accel.cap = None
    if clear_suppress:
      self.gas_suppress_timer = 0.0

  def _parse_model_stop(self, model_v2) -> tuple[bool, float, float, float, float]:
    try:
      pos = model_v2.position
      vel = model_v2.velocity
      px = pos.x
      vx = vel.x
      if len(px) < 2 or len(vx) < 2:
        return False, 1e3, 0.0, 0.0, 0.0
      x_end = _safe_float(px[-1], float("nan"))
      v0 = _safe_float(vx[0], float("nan"))
      v_end = _safe_float(vx[-1], float("nan"))
      py = getattr(pos, "y", None)
      y_end = _safe_float(py[-1], 0.0) if py is not None and len(py) > 0 else 0.0
      if not all(math.isfinite(val) for val in (x_end, y_end, v0, v_end)):
        return False, 1e3, 0.0, 0.0, 0.0
      return True, max(0.0, x_end), y_end, max(0.0, v0), max(0.0, v_end)
    except (AttributeError, TypeError, IndexError):
      return False, 1e3, 0.0, 0.0, 0.0

  def _update_carrot_traffic_green(self, sm, detect_mode: int, *, left_turn: bool = False) -> tuple[bool, bool]:
    carrot_man = None
    try:
      carrot_man = get_carrot_man(sm)
    except Exception:
      carrot_man = None
    if carrot_man is None:
      self.prev_carrot_traffic_state = 0
      return False, False
    cur = int(getattr(carrot_man, "trafficState", 0) or 0)
    if left_turn:
      green_trigger = (detect_mode == 2) and (self.prev_carrot_traffic_state == 1) and (cur == 3)
      stay_stop = cur in (1, 2)
    else:
      green_trigger = (detect_mode == 2) and (self.prev_carrot_traffic_state == 1) and (cur == 2)
      stay_stop = False
    self.prev_carrot_traffic_state = cur
    return green_trigger, stay_stop

  def update(
    self,
    *,
    sm,
    v_ego: float,
    a_ego: float = 0.0,
    pitch: float = 0.0,
    steering_angle_deg: float = 0.0,
    v_cruise: float = 0.0,
    e2e_accel: float = 0.0,
    e2e_should_stop: bool = False,
    lead_status: bool = False,
    d_rel: float = 1e3,
    v_lead: float = 0.0,
    left_blinker: bool = False,
    atc_turn_left: bool = False,
    camera_bump_capped: bool = False,
    curve_offset: float = 0.0,
    lat_accel: float = 0.0,
    reset_state: bool = False,
    disengaged: bool = False,
    gas_pressed: bool = False,
    brake_pressed: bool = False,
    standstill: bool = False,
    soft_hold_active: bool = False,
    traffic_light_detect_mode: int = 0,
    stop_distance_adjust_m: float = 0.0,
    signal_assist_mode: int = 0,
    desired_source: str = "",
    desired_speed_kph: float = 0.0,
    prev_output_a: float = 0.0,
    now: float | None = None,
  ) -> StockTrafficDecision:
    now_t = time.monotonic() if now is None else float(now)
    v_safe = max(0.0, _safe_float(v_ego, 0.0))
    v_kph = v_safe * CV.MS_TO_KPH
    a_ego_safe = _safe_float(a_ego, 0.0)
    pitch_safe = _safe_float(pitch, 0.0)
    steer_deg = _safe_float(steering_angle_deg, 0.0)
    e2e_a = _safe_float(e2e_accel, 0.0)
    d_safe = _safe_float(d_rel, 1e3) if lead_status else 1e3
    detect_mode = int(traffic_light_detect_mode) if traffic_light_detect_mode in (0, 1, 2) else 0
    assist_mode = int(signal_assist_mode) if signal_assist_mode in (0, 1, 2) else 0
    dist_adj = float(np.clip(_safe_float(stop_distance_adjust_m, 0.0), -4.0, 6.0))

    if disengaged:
      self.reset(clear_suppress=True)
      return StockTrafficDecision(reason="disengaged")

    if gas_pressed:
      self.reset(clear_suppress=False)
      self.gas_suppress_timer = GAS_SUPPRESS_S
      return StockTrafficDecision(reason="driver_gas_override")

    self.gas_suppress_timer = max(0.0, self.gas_suppress_timer - self.dt)

    if detect_mode == 0 and assist_mode == 0:
      self.reset(clear_suppress=False)
      return StockTrafficDecision(reason="mode_off")

    suspended = False
    try:
      cs_sm = sm["carState"] if "carState" in sm else None
      suspended = bool(signal_detection_suspended(sm, now=now_t, car_state=cs_sm))
    except Exception:
      suspended = False
    if suspended:
      self.reset(clear_suppress=False)
      return StockTrafficDecision(reason="motorway_suspended")

    if self.green_timer > 0.0:
      self.green_timer = max(0.0, self.green_timer - self.dt)

    v_lead_safe = _safe_float(v_lead, 0.0) if lead_status else 0.0
    cs_left_blinker = bool(left_blinker)
    if not cs_left_blinker and "carState" in sm:
      cs_left_blinker = bool(getattr(sm["carState"], "leftBlinker", False))
    cm_turn_left = bool(atc_turn_left)
    if not cm_turn_left:
      try:
        cm_obj = get_carrot_man(sm)
        cm_turn_left = bool(cm_obj is not None and str(getattr(cm_obj, "atcType", "") or "") in ("turn left", "atc left"))
      except Exception:
        cm_turn_left = False
    left_turn = bool(cs_left_blinker or cm_turn_left)

    model_v2 = sm["modelV2"] if "modelV2" in sm else None
    has_model, x_end, y_end, v0, v_end = self._parse_model_stop(model_v2)
    if has_model:
      self.stop_x_median_buf.append(x_end)
      med_x = float(np.median(self.stop_x_median_buf))
      stop_x_filt = float(self.stop_x_lpf.update(med_x))
      model_v = float(self.model_v_lpf.update(v_end))
    else:
      stop_x_filt = 1e3
      model_v = v_safe

    lead_in_stop_range = bool(lead_status and math.isfinite(d_safe) and d_safe > 0.0 and d_safe < stop_x_filt + 2.0)

    source_blocks_stop = (
      desired_source in CURVE_OR_BUMP_SOURCES
      or (desired_source in CAMERA_SOURCES and (desired_speed_kph <= 0.0 or v_kph > desired_speed_kph + 2.0))
    )
    camera_bump_active = bool(camera_bump_capped and (v_cruise <= 0.0 or v_safe >= v_cruise - 2.5))
    non_signal = bool(
      camera_bump_active
      or curve_offset <= -0.15
      or lat_accel >= 0.80
      or source_blocks_stop
    )

    stop_sign = False
    start_sign = False
    carrot_green_trigger, carrot_stay_stop = self._update_carrot_traffic_green(sm, detect_mode, left_turn=left_turn)

    if detect_mode in (1, 2) and has_model and self.gas_suppress_timer <= 0.0:
      if v_kph < 10.0:
        stop_sign = bool(
          not non_signal
          and x_end < 35.0
          and model_v < 12.0
          and not lead_in_stop_range
          and (e2e_should_stop or e2e_a <= -0.25 or self.state in ("stopping", "stopped"))
        )
      elif v_kph < HIGHWAY_CUTOFF_KPH:
        y_limit = float(np.interp(x_end, [40.0, 120.0], [5.0, 12.0]))
        max_stop_x = float(np.interp(v0 * 3.6, [60.0, 80.0], [120.0, 150.0]))
        scarab_stop = bool(e2e_a <= -0.35 and abs(steer_deg) < 20.0 and model_v < v0 * 0.80)
        stop_sign = bool(
          not non_signal
          and x_end < (d_safe - 3.0 if lead_status else 1e3)
          and x_end < max_stop_x
          and ((model_v < 3.0) or (model_v < v0 * 0.70) or scarab_stop)
          and abs(y_end) < y_limit
        )
        strong_scarab_stop = bool(scarab_stop and e2e_a <= -0.60 and model_v < v0 * 0.65)
        if v_cruise != 0.0 and self.state == "cruise" and a_ego_safe < -1.0 and not strong_scarab_stop:
          stop_sign = False
      else:
        stop_sign = False

      if detect_mode == 2:
        in_low_stop_approach = (self.state == "stopping" and 0.5 < v_kph < 10.8)
        start_sign = bool(
          not stop_sign
          and not in_low_stop_approach
          and (model_v > 5.0 or model_v > v0 + 2.0)
        )

    self.stop_sign_count = (self.stop_sign_count + 1) if stop_sign else 0
    self.clear_sign_count = (self.clear_sign_count + 1) if (not stop_sign) else 0
    self.start_sign_count = (self.start_sign_count + 1) if (start_sign and not stop_sign) else 0
    green_from_model = (detect_mode == 2) and (self.start_sign_count * self.dt > START_CONFIRM_S)

    # Camera SignalStartGuard veto (SignalAssistMode >= 1)
    start_hold = False
    cam_green_confirmed = False
    if self._start_runtime is not None and assist_mode >= 1:
      try:
        start_obs, start_ctx = self._start_runtime.read(sm, now=now)
        departure = bool(
          green_from_model
          or carrot_green_trigger
          or lead_status
          or self.state == "cruise"
        )
        sd = self._start_runtime.guard.update(
          start_ctx["now"],
          start_obs,
          enabled=bool(start_ctx.get("enabled", False)),
          valid=bool(start_ctx.get("valid", False)),
          drive=bool(start_ctx.get("drive", False)),
          gas=bool(gas_pressed),
          speed=v_safe,
          departure=departure,
        )
        if (lead_in_stop_range or (lead_status and d_safe < 15.0 and v_lead_safe > 0.5)) and sd.hold:
          start_hold = False
        else:
          start_hold = bool(sd.hold and not departed_signal_stop(v_safe))
          cam_green_confirmed = bool(
            getattr(sd, "green_confirmed", False)
            and v_safe < (5.0 / 3.6)
            and detect_mode == 2
          )
        self._start_runtime.record(sd, v_safe, stop_x_filt if has_model else 1e3)
      except Exception:
        start_hold = False
        cam_green_confirmed = False

    green_confirmed = bool(green_from_model or carrot_green_trigger or cam_green_confirmed)
    red_confirmed = bool(
      detect_mode in (1, 2)
      and not non_signal
      and not lead_status
      and not lead_in_stop_range
      and self.gas_suppress_timer <= 0.0
      and v_kph < HIGHWAY_CUTOFF_KPH
      and self.stop_sign_count >= STOP_CONFIRM_FRAMES
    )
    lead_receding_release = bool(
      self.state == "stopped" and lead_status and d_safe < 15.0 and v_lead_safe > 0.5
    )

    # State machine
    reason = "cruise"
    if start_hold:
      self.state = "stopped"
      self.actual_stop_distance = 0.0
      self.traffic_state = TRAFFIC_STATE_RED
      reason = "signal_start_guard_hold"
    elif lead_in_stop_range or lead_receding_release:
      self.state = "cruise"
      self.actual_stop_distance = 0.0
      self.traffic_state = TRAFFIC_STATE_GREEN if self.green_timer > 0.0 else TRAFFIC_STATE_OFF
      reason = "lead_in_stop_range"
    elif self.state == "cruise":
      if lead_status:
        self.traffic_state = TRAFFIC_STATE_GREEN if self.green_timer > 0.0 else TRAFFIC_STATE_OFF
        reason = "lead_follow"
      elif red_confirmed and abs(steer_deg) < ENTRY_STEER_LIMIT_DEG and not soft_hold_active:
        ratio = float(np.interp(v_kph, [0.0, 100.0], [1.0, 0.7]))
        init_d = stop_x_filt * float(np.interp(stop_x_filt, [0.0, 50.0], [1.0, ratio]))
        self.state = "stopping"
        self.actual_stop_distance = max(0.0, init_d)
        self.traffic_state = TRAFFIC_STATE_RED
        self.green_timer = 0.0
        reason = "red_stop_enter"
      else:
        self.traffic_state = TRAFFIC_STATE_GREEN if self.green_timer > 0.0 else TRAFFIC_STATE_OFF
    elif self.state == "stopping":
      self.actual_stop_distance = max(0.0, self.actual_stop_distance - v_safe * self.dt)
      if stop_sign and stop_x_filt > 8.0:
        ratio = float(np.interp(v_kph, [0.0, 100.0], [1.0, 0.7]))
        target_d = stop_x_filt * float(np.interp(stop_x_filt, [0.0, 50.0], [1.0, ratio]))
        self.actual_stop_distance += 0.25 * (target_d - self.actual_stop_distance)

      in_low_stop_approach = (0.5 < v_kph < 10.8)
      if green_confirmed and not in_low_stop_approach and not left_turn and not carrot_stay_stop:
        self.state = "cruise"
        self.actual_stop_distance = 0.0
        self.traffic_state = TRAFFIC_STATE_GREEN
        self.green_timer = GREEN_DISPLAY_S
        reason = "green_release_moving"
      elif (self.clear_sign_count >= STOP_CLEAR_FRAMES) and v_safe > 3.0 and not e2e_should_stop:
        self.state = "cruise"
        self.actual_stop_distance = 0.0
        self.traffic_state = TRAFFIC_STATE_OFF
        reason = "red_cleared_far"
      elif v_safe < STOP_HOLD_SPEED_MS or standstill:
        self.state = "stopped"
        self.actual_stop_distance = 0.0
        self.traffic_state = TRAFFIC_STATE_RED
        reason = "red_stopped"
      else:
        self.traffic_state = TRAFFIC_STATE_RED
        reason = "red_stopping"
    elif self.state == "stopped":
      if detect_mode == 0:
        self.state = "cruise"
        self.actual_stop_distance = 0.0
        self.traffic_state = TRAFFIC_STATE_OFF
        reason = "start_guard_released"
      else:
        can_depart = bool(
          detect_mode == 2
          and (carrot_green_trigger if left_turn else (green_confirmed and not carrot_stay_stop))
        )
        if can_depart:
          self.state = "cruise"
          self.actual_stop_distance = 0.0
          self.traffic_state = TRAFFIC_STATE_GREEN
          self.green_timer = GREEN_DISPLAY_S
          reason = "green_release_stopped"
        else:
          self.traffic_state = TRAFFIC_STATE_RED
          reason = "mode1_hold" if detect_mode == 1 else "mode2_hold"

    # Compute deceleration cap / stop override from state
    x_state_override: int | None = None
    a_cap: float | None = None
    force_should_stop = False
    suppress_boost = False
    stop_dist_out = float("inf")
    prepare_active = False

    if self.state == "stopped":
      x_state_override = XSTATE_E2E_STOPPED
      a_cap = -0.25
      force_should_stop = True
      suppress_boost = True
      stop_dist_out = 0.0
    elif self.state == "stopping":
      x_state_override = XSTATE_E2E_STOP
      suppress_boost = True
      d_stop = max(0.0, self.actual_stop_distance + dist_adj)
      stop_dist_out = d_stop
      if v_safe < STOP_HOLD_SPEED_MS:
        a_stop = -0.25
        force_should_stop = True
      else:
        a_req = -(v_safe ** 2) / (2.0 * max(1.0, d_stop))
        dh_extra = float(np.clip((-pitch_safe - 0.02) * 4.0, 0.0, 0.30)) if pitch_safe < -0.02 else 0.0
        finish_floor = -0.35 if (v_safe < 1.5 and d_stop < 2.0) else -0.20
        a_stop = float(np.clip(a_req * 1.08 - dh_extra, -2.20, finish_floor))
        if v_safe < 1.8 and d_stop > 1.2 and pitch_safe >= -0.03:
          flare = max(a_stop, min(a_req - 0.14, -0.25))
          w_f = float(np.clip(np.interp(v_safe, [0.35, 1.8], [0.85, 0.0]), 0.0, 0.85))
          a_stop = a_stop + w_f * (flare - a_stop)
      a_cap = min(e2e_a, a_stop) if a_stop < 0.0 else a_stop

    # Camera SignalStopPrepare gentle moving pre-deceleration (SignalAssistMode == 2)
    if (
      self._prepare_runtime is not None
      and assist_mode == 2
      and detect_mode != 0
      and self.state == "cruise"
      and not reset_state
      and not gas_pressed
      and not brake_pressed
      and not soft_hold_active
      and (5.0 / 3.6) < v_safe < (HIGHWAY_CUTOFF_KPH / 3.6)
      and "radarState" in sm
      and not prepare_lead_blocked(sm["radarState"])
    ):
      try:
        prep_obs, prep_ctx = self._prepare_runtime.read(sm, now=now)
        cs = sm["carState"] if "carState" in sm else None
        blinker = bool(getattr(cs, "leftBlinker", False) or getattr(cs, "rightBlinker", False)) if cs is not None else False
        pd = self._prepare_runtime.prepare.update(
          prep_ctx["now"],
          prep_obs,
          enabled=bool(prep_ctx.get("enabled", False)),
          valid=bool(prep_ctx.get("valid", False)),
          drive=bool(prep_ctx.get("drive", False)),
          speed=v_safe,
          gas=bool(gas_pressed),
          brake=bool(brake_pressed),
          lead=prepare_lead_blocked(sm["radarState"]),
          turning=bool(prep_ctx.get("turning", True)) or blinker,
          model_stopping=False,
          entry_allowed=self.gas_suppress_timer <= 0.0,
          geometry=prep_ctx.get("geometry", lambda _box: None),
          alignment=prep_ctx.get("alignment"),
          night_geometry=prep_ctx.get("night_geometry"),
        )
        actuate = bool(pd.active and prep_ctx.get("actuate", True))
        prev_prep = a_ego_safe if self.prev_a_for_prepare is None else self.prev_a_for_prepare
        base_in = prev_output_a if a_cap is None else a_cap
        prep_a = self.prepare_accel.apply(base_in, prev_prep, self.dt, actuate)
        if actuate:
          prepare_active = True
          a_cap = prep_a if a_cap is None else min(a_cap, prep_a)
          self.traffic_state = TRAFFIC_STATE_RED
          x_state_override = XSTATE_E2E_STOP_PREPARE
          suppress_boost = True
          reason = "signal_stop_prepare"
        self.prev_a_for_prepare = prep_a
        self._prepare_runtime.record_prepare(pd)
      except Exception:
        self.prepare_accel.cap = None
    else:
      self.prepare_accel.cap = None
      self.prev_a_for_prepare = prev_output_a

    return StockTrafficDecision(
      traffic_state=int(self.traffic_state),
      x_state_override=x_state_override,
      a_cap=a_cap,
      force_should_stop=force_should_stop,
      suppress_accel_boost=suppress_boost,
      stop_distance=stop_dist_out,
      prepare_active=prepare_active,
      reason=reason,
    )
